"""Independent public-record notary; never a substitute arithmetic verifier.

Private words never enter the notary. Actual hiding PCS roots are retained by
the prover; public object roots are independently recomputed. Whole-training
acceptance remains unavailable until the complete arithmetic bridge exists.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import hmac
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import tempfile

try:
    from .registration import (CHANGING_NAMES, STATE_NAMES, PRIVATE_NAMES, PUBLIC_STATE_NAMES,
                               RegistrationError, build_step_record, canonical_bytes, digest,
                               require_hex, strict_loads, recipe_payload, object_root,
                               validate_private_commitments, validate_tensor, validate_state, state_roots, normalize_recipe,
                               training_stream_policy, training_stream_expected, TRAINING_STREAM_BYTES, TRAINING_STREAM_EVENTS)
    from .proof_journal import PublicProofJournal, read_frames, scan_frames
except ImportError:
    from registration import (CHANGING_NAMES, STATE_NAMES, PRIVATE_NAMES, PUBLIC_STATE_NAMES,
                              RegistrationError, build_step_record, canonical_bytes, digest,
                              require_hex, strict_loads, recipe_payload, object_root,
                              validate_private_commitments, validate_tensor, validate_state, state_roots, normalize_recipe,
                              training_stream_policy, training_stream_expected, TRAINING_STREAM_BYTES, TRAINING_STREAM_EVENTS)
    from proof_journal import PublicProofJournal, read_frames, scan_frames


class VerificationError(ValueError):
    pass


DECLARED_TRAINING_SCOPE = "declared-two-step-training-relation"
DECLARED_TRAINING_RELATION = "deepseek-s8-fp32-given-W0-two-step-custom-vjp-v1"


class _VerifiedTrainingRelation:
    """Process-private result capability; never loaded from public JSON."""
    __slots__ = ("token", "summary_bytes")

    def __init__(self, token, summary):
        self.token = token
        self.summary_bytes = canonical_bytes(summary)


def _require_declared_training_scope(value):
    # Metadata validation only. The caller must ALSO be the pinned actual-byte
    # Reader path with expected/history/hash checks and the native/global audit.
    if (type(value) is not dict or value.get("schema") != "deepseek-required-training-stream-receipt-v1"
            or value.get("scope") != DECLARED_TRAINING_SCOPE or value.get("relation_id") != DECLARED_TRAINING_RELATION
            or value.get("verified") is not True or value.get("bridge_verified") is not True
            or value.get("independent_verification") is not True or value.get("actual_stream_bytes_verified") is not True
            or value.get("streamed_events_verified") is not True or value.get("required_interfaces_closed") is not True
            or value.get("required_components") != _required_training_components()
            or any(value.get(key) is not True for key in ("declared_training_relation_verified", "whole_training_verified",
                                                        "full_step_verified", "whole_chain_verified"))):
        raise VerificationError("genuine independently verified closed declared two-step relation required")
    if any(value.get(key) is not False for key in ("all_trace_verified", "raw_code_and_i64_capture_bridge_verified",
                                                 "seed_to_w0_verified", "end_to_end_zero_knowledge_claim")):
        raise VerificationError("declared-training receipt overclaims trace/initialization/privacy")


def _proof_operation(function):
    from functools import wraps
    @wraps(function)
    def guarded(self, *args, **kwargs):
        try:
            return function(self, *args, **kwargs)
        except BaseException:
            if self._proof_audit_started:
                self._poisoned = True
                if self._journal is not None:
                    try:
                        self._journal.append("abort", {"schema": "deepseek-proof-attempt-aborted-v1",
                            "registration_digest": digest(self._registration)})
                    except BaseException:
                        # A partial frame already makes restart fail closed.
                        # Preserve the original failure, without truncation.
                        pass
            raise
    return guarded


def _data_module():
    try:
        from . import dataset_s8 as dataset
    except ImportError:
        import importlib
        dataset = importlib.import_module("marin_fp8_cpu.deepseek_cpu.dataset_s8")
    return dataset


def _source_fingerprints(trace_enabled=False):
    directory = Path(__file__).resolve().parent
    paths = {name: directory / name for name in ("registration.py", "verifier.py", "proof_journal.py")}
    paths["dataset_s8.py"] = Path(_data_module().__file__).resolve()
    import importlib
    paths["dataset.py"] = Path(importlib.import_module("marin_fp8_cpu.deepseek_cpu.dataset").__file__).resolve()
    if trace_enabled:
        paths["trace_commitment.py"] = directory / "trace_commitment.py"
        import importlib.util
        spec = importlib.util.find_spec("marin_fp8_cpu.deepseek_cpu.trace_capture")
        if spec is None or spec.origin is None:
            raise VerificationError("approved trace capture source is unavailable")
        paths["trace_capture.py"] = Path(spec.origin).resolve()
    return {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in paths.items()}


class RegistryVerifier:
    """Trusted verifier configuration; proof/record inputs are untrusted.

    Replaying a persisted notary journal revalidates original records, not saved
    acceptance flags. Only one process may own a notary journal at a time.
    """
    def __init__(self, expected_recipe, public_dataset, *, journal_path=None, component_verifier=None, trace_packet_verifier=None,
                 native_kernel_verifier=None, training_stream_verifier=None):
        if component_verifier is not None and type(component_verifier) is not PinnedComponentVerifier:
            raise VerificationError("component verifier must be the pinned genuine executable adapter")
        if trace_packet_verifier is not None and type(trace_packet_verifier) is not PinnedTracePacketVerifier:
            raise VerificationError("trace packet verifier must be the pinned genuine executable adapter")
        if native_kernel_verifier is not None and type(native_kernel_verifier) is not PinnedNativeKernelVerifier:
            raise VerificationError("native kernel verifier must be the pinned genuine executable adapter")
        if training_stream_verifier is not None and type(training_stream_verifier) is not PinnedTrainingStreamVerifier:
            raise VerificationError("training stream verifier must be the pinned genuine executable adapter")
        self._training_policy = training_stream_policy(expected_recipe)
        if training_stream_verifier is not None and (self._training_policy is None
                or self._training_policy["verifier_sha256"] != training_stream_verifier.sha256):
            raise VerificationError("training stream verifier differs from approved recipe pin")
        self._data = _data_module()
        self._dataset = self._data.verify_dataset(public_dataset, require_source_membership=True)
        self._trace_policy = None
        if "trace_protocol" in expected_recipe:
            from_registration = sys.modules[recipe_payload.__module__]
            self._trace_policy = from_registration._trace_module().trace_policy(expected_recipe)
        self._source_sha256 = _source_fingerprints(self._trace_policy is not None)
        self._recipe = deepcopy(expected_recipe)
        self._native_kernel_cases = None
        if "native_kernel_cases" in expected_recipe:
            self._native_kernel_cases = sys.modules[recipe_payload.__module__]._trace_module().native_kernel_policy(expected_recipe)
        self._key = secrets.token_bytes(32)
        self._registration = None
        self._state = None
        self._private = None
        self._roots = None
        self._allocated = set()
        self._records = []
        self._poisoned = False
        self._journal = None
        self._replaying_journal = False
        self._component_verifier = component_verifier
        self._trace_packet_verifier = trace_packet_verifier
        self._native_kernel_verifier = native_kernel_verifier
        self._training_stream_verifier = training_stream_verifier
        self._verified_training_stream = False
        self._verified_relation_token = object()
        self._verified_training_relation = None
        self._proof_audit_started = False
        self._original_root_geometry = {}
        self._proof_root_counts = {}
        self._internal_proof_roots = set()
        self._proof_auxiliary_digests = set()
        self._complete_proof_header_inventory = True
        self._verified_trace_packets = set()
        self._reserved_proof_digests = set()
        if journal_path is not None:
            path = Path(journal_path)
            if path.exists():
                journal = PublicProofJournal(path)
                self._replaying_journal = True
                try:
                    for metadata, offset, length, _ in scan_frames(path):
                        payload = None
                        if metadata["kind"] in ("registration", "step-record", "proof"):
                            cap = 512 << 20 if metadata["kind"] == "proof" else 16 << 20
                            if length > cap:
                                raise VerificationError("journal payload byte cap")
                            with path.open("rb") as source:
                                source.seek(offset); payload = source.read(length)
                        record = strict_loads(payload) if metadata["kind"] in ("registration", "step-record") else None
                        if metadata["kind"] == "registration":
                            if metadata["context"] != {"registration_digest": digest(record)}:
                                raise VerificationError("registration journal context")
                            self.register(record)
                        elif metadata["kind"] == "step-record":
                            if metadata["context"] != {"registration_digest": digest(self._registration),
                                    "record_digest": digest(record), "step": record.get("step")}:
                                raise VerificationError("step journal context")
                            self.append_step(record)
                        elif metadata["kind"] == "proof":
                            # Actual bytes are reverified. Saved success receipts
                            # never restore the audit or a cryptographic cursor.
                            context = metadata["context"]
                            if type(context) is not dict or set(context) != {"step", "packet_kind", "projection", "count", "expected_sha256"}:
                                raise VerificationError("trace proof journal context fields")
                            expected = self.trace_packet_expected(context["step"], context["packet_kind"],
                                                                 projection=context["projection"], count=context["count"])
                            if context["expected_sha256"] != hashlib.sha256(canonical_bytes(expected)).hexdigest():
                                raise VerificationError("trace proof journal expected-record context")
                            self.verify_trace_packet(context["step"], context["packet_kind"], payload,
                                                     projection=context["projection"], count=context["count"])
                        elif metadata["kind"] == "native-proof":
                            context = metadata["context"]
                            if type(context) is not dict or set(context) != {"step", "kernel_id", "expected_sha256"}:
                                raise VerificationError("native proof journal context fields")
                            expected = self.native_kernel_expected(context["step"], context["kernel_id"])
                            if context["expected_sha256"] != hashlib.sha256(canonical_bytes(expected)).hexdigest():
                                raise VerificationError("native proof journal record context")
                            self.verify_native_kernel(context["step"], context["kernel_id"], path,
                                _frame=(offset, length, metadata["payload_sha256"]))
                        elif metadata["kind"] == "training-proof":
                            context = metadata["context"]
                            if type(context) is not dict or set(context) != {"expected_sha256"}:
                                raise VerificationError("training stream journal context fields")
                            expected = self.training_stream_expected()
                            if context["expected_sha256"] != hashlib.sha256(canonical_bytes(expected)).hexdigest():
                                raise VerificationError("training stream journal accepted-history context")
                            self.verify_training_stream(path, _frame=(offset, length, metadata["payload_sha256"]))
                        elif metadata["kind"] == "abort":
                            raise VerificationError("proof attempt is durably aborted; fresh registration/owners required")
                        else:
                            raise VerificationError("notary journal contains unexpected frame kind")
                except BaseException:
                    journal.close()
                    raise
                finally:
                    self._replaying_journal = False
                self._journal = journal
            else:
                self._journal = PublicProofJournal(path, create=True)

    @property
    def state(self):
        return deepcopy(self._state)

    @property
    def registration(self):
        return deepcopy(self._registration)

    @property
    def records(self):
        return deepcopy(self._records)

    @property
    def private_commitments(self):
        return deepcopy(self._private)

    def _public_state(self, state):
        if type(state) is not dict or set(state) != set(PUBLIC_STATE_NAMES):
            raise VerificationError("exactly public counters/LR/loader payloads required")
        return {"counters": validate_tensor("counters", state["counters"]),
                "lr": validate_tensor("lr", state["lr"]), "loader": deepcopy(state["loader"])}

    def _receipt(self, kind, artifact_digest, step=0):
        body = {"schema": "deepseek-notary-receipt-v1", "kind": kind,
                "run_id": self._registration["run_id"], "registration_digest": digest(self._registration),
                "artifact_digest": artifact_digest, "step": step, "proof_status": "pending",
                "verifier_source_digest": digest(self._source_sha256),
                "scope": "opaque-private-root/public-object notary; arithmetic and PCS-to-training binding pending"}
        if self._trace_policy is not None:
            body["trace_layout_sha256"] = self._trace_policy["layout_sha256"]
            body["capture_mode"] = self._trace_policy["capture_mode"]
            body["scope"] = "opaque-private-state/trace-root notary; replay correspondence and arithmetic/PCS binding pending"
        body["authenticator"] = hmac.new(self._key, canonical_bytes(body), hashlib.sha256).hexdigest()
        return body

    def check_receipt(self, receipt, *, kind, artifact_digest, step=0):
        if self._registration is None or type(receipt) is not dict:
            raise VerificationError("no registration receipt")
        if canonical_bytes(receipt) != canonical_bytes(self._receipt(kind, artifact_digest, step)):
            raise VerificationError("receipt authentication/context")

    def _begin(self):
        if self._poisoned:
            raise VerificationError("notary session poisoned")
        self._poisoned = True

    def register(self, registration):
        self._begin()
        if self._registration is not None:
            raise VerificationError("duplicate registration/run")
        if type(registration) is not dict:
            raise VerificationError("registration schema")
        require_hex(registration.get("run_id"), "run ID")
        if registration["run_id"] == "0" * 64:
            raise VerificationError("zero run ID")
        objects = registration.get("objects")
        if type(objects) is not dict or set(objects) != set(PUBLIC_STATE_NAMES) | {"dataset", "recipe"}:
            raise VerificationError("registration must omit all private tensor payloads")
        state = self._public_state({name: objects[name] for name in PUBLIC_STATE_NAMES})
        private = validate_private_commitments(registration.get("private_commitments"))
        expected_objects = dict(state, dataset=self._dataset.to_payload(), recipe=recipe_payload(self._recipe))
        roots = state_roots(state, private)
        roots.update({name: object_root(name, expected_objects[name]) for name in ("dataset", "recipe")})
        if len(set(roots.values())) != 9:
            raise VerificationError("logical objects collide across commitment schemes")
        expected = {"schema": "deepseek-registration-v1", "run_id": registration["run_id"],
                    "commitment_scheme": "native-private-pcs-and-typed-public-merkle-v1",
                    "objects": expected_objects, "private_commitments": private, "roots": roots,
                    "initial_conditions": "pending-complete-proof", "proof_status": "pending", "object_count": 9}
        if canonical_bytes(registration) != canonical_bytes(expected):
            raise VerificationError("registration/public dataset/recipe/root mismatch")
        self._data.validate_loader_payload(self._dataset, state["loader"], expected_next_batch=0)
        if canonical_bytes(state["loader"]) != canonical_bytes(self._data.initial_cursor(self._dataset)):
            raise VerificationError("fresh public initial loader")
        if any(word != "00000000" for word in state["counters"]["words_hex"]):
            raise VerificationError("fresh public counters")
        import struct
        lr = struct.pack(">f", 0.0006).hex()
        if struct.pack(">f", self._recipe["optimizer"]["learning_rate"]).hex() != lr or state["lr"]["words_hex"] != [lr]:
            raise VerificationError("registered learning-rate constant")
        if self._journal is not None:
            self._journal.append("registration", {"registration_digest": digest(expected)}, canonical_bytes(expected))
        self._registration, self._state = deepcopy(expected), deepcopy(state)
        self._private = private
        self._roots = {name: roots[name] for name in STATE_NAMES}
        self._allocated.update(roots.values())
        self._poisoned = False
        return self._receipt("registration-recorded", digest(expected))

    def expected_batch(self):
        if self._registration is None or self._poisoned or len(self._records) >= 2:
            raise VerificationError("no next registered batch")
        return self._data.make_batch(self._dataset, self._state["loader"]).to_payload()

    def append_step(self, record):
        self._begin()
        if self._registration is None or self._proof_audit_started or len(self._records) >= 2 or type(record) is not dict:
            raise VerificationError("step without registration, trailing step or schema")
        step = len(self._records) + 1
        previous = digest(self._records[-1]) if self._records else digest(self._registration)
        expected_batch = self._data.verify_batch(self._dataset, record.get("batch"), self._state["loader"]).to_payload()
        outgoing = self._public_state(record.get("outgoing_state"))
        private = validate_private_commitments(record.get("outgoing_private"))
        if any(value["root"] in self._allocated for value in private.values()):
            raise VerificationError("private physical root reused across versions")
        if outgoing["lr"] != self._state["lr"]:
            raise VerificationError("constant learning rate changed")
        expected = {"schema": "deepseek-step-record-v1", "run_id": self._registration["run_id"],
                    "registration_digest": digest(self._registration), "step": step, "previous_digest": previous,
                    "dataset_root": self._registration["roots"]["dataset"], "recipe_root": self._registration["roots"]["recipe"],
                    "incoming_roots": self._roots, "outgoing_roots": state_roots(outgoing, private),
                    "batch_root": object_root("batch", expected_batch), "batch": expected_batch,
                    "outgoing_state": outgoing, "outgoing_private": private,
                    "new_object_names": list(CHANGING_NAMES) + ["batch"], "new_object_count": 7, "proof_status": "pending"}
        new_roots = [expected["outgoing_roots"][name] for name in CHANGING_NAMES] + [expected["batch_root"]]
        trace_roots = []
        if self._trace_policy is not None:
            trace = sys.modules[recipe_payload.__module__]._trace_module()
            header = trace.make_trace_header(self._registration, previous, step, self._roots,
                                            expected["outgoing_roots"], expected["batch_root"], self._trace_policy)
            descriptor = trace.validate_trace_descriptor(record.get("trace_commitment"), header, self._trace_policy)
            expected["trace_commitment"] = descriptor
            expected["schema"] = "deepseek-step-record-with-trace-v1"
            expected["new_object_names"].append("intermediate_trace")
            expected["new_object_count"] = 8
            new_roots.append(descriptor["aggregate_sha256"])
            trace_roots = [page["native"]["root"] for page in descriptor["pages"]]
        all_new_roots = new_roots + trace_roots
        if len(set(all_new_roots)) != len(all_new_roots) or any(root in self._allocated for root in all_new_roots):
            raise VerificationError("new logical/physical object root collision")
        if canonical_bytes(record) != canonical_bytes(expected):
            raise VerificationError("record order/context/roots/payload mismatch")
        self._data.validate_loader_payload(self._dataset, outgoing["loader"], expected_next_batch=step)
        if outgoing["loader"] != expected_batch["cursor_after"]:
            raise VerificationError("outgoing loader differs from batch transition")
        before = [int(word, 16) for word in self._state["counters"]["words_hex"]]
        after = [int(word, 16) for word in outgoing["counters"]["words_hex"]]
        if any(a != b + 1 for a, b in zip(after, before)):
            raise VerificationError("counter transition")
        if self._journal is not None:
            self._journal.append("step-record", {"registration_digest": digest(self._registration),
                                 "record_digest": digest(record), "step": step}, canonical_bytes(record))
        self._records.append(deepcopy(record))
        self._state = deepcopy(outgoing)
        self._private = deepcopy(private)
        self._roots = deepcopy(record["outgoing_roots"])
        self._allocated.update(all_new_roots)
        self._poisoned = False
        return self._receipt("step-recorded", digest(record), step)

    def component_binding(self, step, component, public_io):
        if self._poisoned or type(step) is not int or step not in (1, 2) or step > len(self._records):
            raise VerificationError("component needs a recorded step")
        if component != "exact-e4m3fn-dot-rne32-v1":
            raise VerificationError("unapproved bounded component")
        if type(public_io) is not dict or set(public_io) != {"lhs", "rhs", "output"}:
            raise VerificationError("component public IO schema")
        a, b = public_io["lhs"], public_io["rhs"]
        if type(a) is not list or type(b) is not list or not 1 <= len(a) == len(b) <= 128:
            raise VerificationError("bounded dot length")
        if any(type(word) is not int or not 0 <= word <= 0xffffffff for word in a + b + [public_io["output"]]):
            raise VerificationError("component raw words")
        return {"schema": "deepseek-component-binding-v1", "run_id": self._registration["run_id"],
                "step": step, "registration_digest": digest(self._registration),
                "record_digest": digest(self._records[step - 1]), "recipe_root": self._registration["roots"]["recipe"],
                "component": component, "public_io": deepcopy(public_io)}

    def verify_component(self, binding, proof_bytes):
        if self._component_verifier is None:
            raise VerificationError("genuine component proof verifier is not configured")
        expected = self.component_binding(binding.get("step"), binding.get("component"), binding.get("public_io"))
        if canonical_bytes(binding) != canonical_bytes(expected):
            raise VerificationError("component registry/record binding mismatch")
        return self._component_verifier.verify(expected, proof_bytes)

    def finish_training(self, *args, **kwargs):
        if args or kwargs:
            raise VerificationError("finish_training accepts no flags or supplied receipts")
        summary = self._current_declared_training_summary()
        if summary is None:
            raise VerificationError("complete declared two-step relation has not been independently verified")
        body = dict(summary, schema="deepseek-declared-training-acceptance-v1", kind="declared-training-verified",
                    proof_status="verified-declared-relation", verifier_source_digest=digest(self._source_sha256),
                    final_state_roots=deepcopy(self._records[-1]["outgoing_roots"]))
        body["authenticator"] = hmac.new(self._key, canonical_bytes(body), hashlib.sha256).hexdigest()
        return body

    def _current_declared_training_summary(self):
        result = getattr(self, "_verified_training_relation", None)
        token = getattr(self, "_verified_relation_token", None)
        if (getattr(self, "_poisoned", True) or token is None or type(result) is not _VerifiedTrainingRelation
                or result.token is not token or not getattr(self, "_verified_training_stream", False)
                or not getattr(self, "_proof_audit_started", False)
                or not getattr(self, "_complete_proof_header_inventory", False)):
            return None
        try:
            summary = strict_loads(result.summary_bytes)
            expected = self.training_stream_expected()
            policy = self._training_policy
            if (summary["scope"] != DECLARED_TRAINING_SCOPE or summary["relation_id"] != DECLARED_TRAINING_RELATION
                    or summary["declared_training_relation_verified"] is not True
                    or summary["expected_sha256"] != hashlib.sha256(canonical_bytes(expected)).hexdigest()
                    or summary["registration_digest"] != digest(self._registration)
                    or summary["record_digests"] != [digest(r) for r in self._records]
                    or summary["run_id"] != self._registration["run_id"]
                    or summary["verifier_binary_sha256"] != policy["verifier_sha256"]
                    or type(self._training_stream_verifier) is not PinnedTrainingStreamVerifier
                    or self._training_stream_verifier.sha256 != summary["verifier_binary_sha256"]):
                return None
            return summary
        except (KeyError, TypeError, ValueError, AttributeError):
            return None

    def trace_packet_expected(self, step, packet_kind, *, projection=0, count=8):
        if self._trace_policy is None or self._poisoned or type(step) is not int or not 1 <= step <= len(self._records):
            raise VerificationError("trace packet needs an approved recorded step")
        if (packet_kind not in ("master-bf16-cast-v1", "trace-exact-e4-dot-v1") or type(projection) is not int or projection != 0
                or type(count) is not int or not 1 <= count <= 8 or (packet_kind == "trace-exact-e4-dot-v1" and count != 8)):
            raise VerificationError("bounded trace packet kind/geometry")
        record = self._records[step - 1]
        descriptor = record["trace_commitment"]
        masters = (self._registration["private_commitments"] if step == 1 else self._records[step - 2]["outgoing_private"])["masters"]
        if masters["root"] != record["incoming_roots"]["masters"]:
            raise VerificationError("trace packet original master handoff")
        binding = {"profile_id": self._trace_policy["layout"]["profile_id"], "run_id": self._registration["run_id"],
            "step": step, "registration_digest": digest(self._registration), "record_digest": digest(record),
            "trace_header_sha256": descriptor["header_sha256"], "trace_layout_sha256": self._trace_policy["layout_sha256"]}
        return {"schema": "deepseek-original-trace-packet-expected-v1", "packet_kind": packet_kind, "projection": projection,
            "count": count, "binding": binding, "layout": deepcopy(self._trace_policy["layout"]),
            "trace_pages": [{"page_index": p["index"], "logical_offset": p["offset"], "count": p["count"],
                             "descriptor": deepcopy(p["native"])} for p in descriptor["pages"]], "masters_root": deepcopy(masters)}

    @_proof_operation
    def verify_trace_packet(self, step, packet_kind, proof_bytes, *, projection=0, count=8):
        if self._trace_packet_verifier is None:
            raise VerificationError("genuine original-trace packet verifier is not configured")
        expected = self.trace_packet_expected(step, packet_kind, projection=projection, count=count)
        self._start_proof_audit()
        packet_key = (step, packet_kind, projection)
        if packet_key in self._verified_trace_packets:
            raise VerificationError("trace packet already verified in this proof inventory")
        result = self._trace_packet_verifier.verify(expected, proof_bytes)
        self._audit_trace_receipt(result["receipt"])
        if self._journal is not None:
            self._journal.append("proof", {"step": step, "packet_kind": packet_kind, "projection": projection,
                "count": count, "expected_sha256": hashlib.sha256(canonical_bytes(expected)).hexdigest()}, proof_bytes)
        self._verified_trace_packets.add(packet_key)
        self._poisoned = False
        return result

    def _start_proof_audit(self):
        pilot_headers = set()
        if not self._proof_audit_started and len(self._records) == 2:
            for recorded_step in (1, 2):
                for kind, sizes in (("master-bf16-cast-v1", range(1, 9)), ("trace-exact-e4-dot-v1", (8,))):
                    for size in sizes:
                        candidate = self.trace_packet_expected(recorded_step, kind, count=size)
                        pilot_headers.add(hashlib.sha256(canonical_bytes(candidate)).hexdigest())
            if self._native_kernel_cases is not None:
                for recorded_step in (1, 2):
                    for kernel_id in self._native_kernel_cases:
                        candidate = self.native_kernel_expected(recorded_step, kernel_id)
                        pilot_headers.add(hashlib.sha256(canonical_bytes(candidate)).hexdigest())
            if self._training_policy is not None:
                pilot_headers.add(hashlib.sha256(canonical_bytes(self.training_stream_expected())).hexdigest())
        self._begin()
        if len(self._records) != 2:
            raise VerificationError("deferred trace proof phase requires both recorded steps")
        if not self._proof_audit_started:
            descriptors = list(self._registration["private_commitments"].values())
            for record in self._records:
                descriptors.extend(record["outgoing_private"].values())
                descriptors.extend(p["native"] for p in record["trace_commitment"]["pages"])
            self._original_root_geometry = {d["root"]: d["variables"] for d in descriptors}
            if len(self._original_root_geometry) != len(descriptors):
                raise VerificationError("original proof source root reused")
            self._reserved_proof_digests = set(self._allocated) | set(self._source_sha256.values()) | {digest(self._registration)}
            for record in self._records:
                self._reserved_proof_digests.update((digest(record), record["trace_commitment"]["header_sha256"],
                                                    record["trace_commitment"]["layout_sha256"]))
            # Reserve every allowed bounded pilot header before registering
            # any fresh proof helper. Packet boundaries do not alter the trace.
            self._reserved_proof_digests.update(pilot_headers)
            self._proof_audit_started = True

    def native_kernel_expected(self, step, kernel_id):
        if (self._native_kernel_cases is None or self._poisoned or type(step) is not int
                or not 1 <= step <= len(self._records) or kernel_id not in self._native_kernel_cases):
            raise VerificationError("native kernel requires an approved recorded case/step")
        trace = sys.modules[recipe_payload.__module__]._trace_module()
        return trace.native_kernel_expected(self._registration, self._records[step - 1], kernel_id)

    @_proof_operation
    def verify_native_kernel(self, step, kernel_id, proof_path, *, _frame=None):
        if self._native_kernel_verifier is None:
            raise VerificationError("genuine original-native kernel verifier is not configured")
        expected = self.native_kernel_expected(step, kernel_id)
        self._start_proof_audit()
        key = (step, "native-kernel:" + kernel_id, 0)
        if key in self._verified_trace_packets:
            raise VerificationError("native kernel already verified in this proof inventory")
        def accepted(snapshot, result):
            self._audit_trace_receipt(result["receipt"])
            if self._journal is not None:
                self._journal.append_file("native-proof", {"step": step, "kernel_id": kernel_id,
                    "expected_sha256": hashlib.sha256(canonical_bytes(expected)).hexdigest()}, snapshot,
                    max_bytes=expected["stream_limits"]["max_total_bytes"])
        result = self._native_kernel_verifier.verify(expected, proof_path, frame=_frame, on_verified=accepted)
        self._verified_trace_packets.add(key)
        self._poisoned = False
        return result

    def training_stream_expected(self):
        if self._training_policy is None or self._poisoned or self._registration is None or len(self._records) != 2:
            raise VerificationError("training stream requires opt-in policy and both accepted records")
        # These objects are this notary's accepted history, not RPC proposal data.
        return training_stream_expected(self._registration, self._records)

    @_proof_operation
    def verify_training_stream(self, proof_path, *, _frame=None):
        if self._training_stream_verifier is None:
            raise VerificationError("genuine required-training stream verifier is not configured")
        if self._journal is None and not self._replaying_journal:
            raise VerificationError("final training verification requires the durable notary journal")
        expected = self.training_stream_expected()
        self._start_proof_audit()
        if not self._complete_proof_header_inventory:
            raise VerificationError("prior graph proof lacks complete Program-header audit; whole stream needs a fresh fully audited inventory")
        if self._verified_training_stream:
            raise VerificationError("required-training stream already verified in this inventory")
        audited_and_journaled = False
        def accepted(snapshot, result):
            nonlocal audited_and_journaled
            self._audit_trace_receipt(result["receipt"], training=True)
            if self._journal is not None:
                self._journal.append_file("training-proof", {
                    "expected_sha256": hashlib.sha256(canonical_bytes(expected)).hexdigest()}, snapshot,
                    max_bytes=TRAINING_STREAM_BYTES)
            # During replay the scanner already authenticated these actual
            # bytes under the locked durable journal; never append a duplicate.
            audited_and_journaled = True
        result = self._training_stream_verifier.verify(expected, proof_path, frame=_frame, on_verified=accepted)
        if not audited_and_journaled:
            raise VerificationError("training reader did not complete audit and durable-byte journal path")
        # Public IPC remains bounded: large root/auxiliary audit lists stay with
        # this verifier. Replay recomputes them from actual journal proof bytes.
        receipt = result["receipt"]
        summary = {"scope": DECLARED_TRAINING_SCOPE, "relation_id": DECLARED_TRAINING_RELATION,
                "run_id": self._registration["run_id"], "registration_digest": digest(self._registration),
                "record_digests": [digest(r) for r in self._records],
                "recipe_root": self._registration["roots"]["recipe"], "dataset_root": self._registration["roots"]["dataset"],
                "independent_verification": True, "actual_stream_bytes_verified": True,
                "expected_sha256": receipt["expected_sha256"], "proof_sha256": receipt["proof_sha256"],
                "proof_bytes": receipt["proof_bytes"], "receipt_sha256": result["receipt_sha256"],
                "verifier_binary_sha256": result["verifier_binary_sha256"],
                "required_components": 119, "required_interfaces_closed": True,
                "opening_roots_audited": len(receipt["opening_charges"]),
                "auxiliary_digests_audited": len(receipt["auxiliary_digests"]),
                "declared_training_relation_verified": True,
                "whole_training_verified": True, "full_step_verified": True, "all_trace_verified": False,
                "whole_chain_verified": True, "raw_code_and_i64_capture_bridge_verified": False, "seed_to_w0_verified": False,
                "end_to_end_zero_knowledge_claim": False}
        # This mint occurs only AFTER the independent Reader, global audit AND
        # durable actual-byte journal append. No saved JSON flag restores it.
        self._verified_training_relation = _VerifiedTrainingRelation(self._verified_relation_token, summary)
        self._verified_training_stream = True
        self._poisoned = False
        return deepcopy(summary)

    def _audit_trace_receipt(self, receipt, *, training=False):
        """Audit counts/digests derived by the pinned proof parser/verifier."""
        charges, auxiliary = receipt.get("opening_charges"), receipt.get("auxiliary_digests")
        root_cap, aux_cap = ((TRAINING_AUDIT_ITEMS, TRAINING_AUXILIARY_ITEMS) if training else (1024, 16384))
        if type(charges) is not list or not 1 <= len(charges) <= root_cap or type(auxiliary) is not list or not 1 <= len(auxiliary) <= aux_cap:
            raise VerificationError("trace proof opening/auxiliary audit census")
        counts, internal, packet_roots = dict(self._proof_root_counts), set(), set()
        saw_original = False
        for charge in charges:
            if type(charge) is not dict or set(charge) != {"root", "variables", "openings", "category"}:
                raise VerificationError("trace proof root charge schema")
            root = require_hex(charge["root"], "proof tensor root")
            variables, openings = charge["variables"], charge["openings"]
            if type(variables) is not int or not 15 <= variables <= 23 or type(openings) is not int or not 1 <= openings <= 5:
                raise VerificationError("trace proof geometry/opening count")
            if root == "0" * 64 or root in packet_roots:
                raise VerificationError("proof root charges must be canonically aggregated")
            packet_roots.add(root)
            if charge["category"] == "original":
                if self._original_root_geometry.get(root) != variables:
                    raise VerificationError("unregistered original proof source")
                saw_original = True
            elif charge["category"] == "internal":
                if root in self._reserved_proof_digests or root in self._internal_proof_roots or root in self._proof_auxiliary_digests:
                    raise VerificationError("fresh internal proof root reused or aliases a registered/auxiliary root")
                internal.add(root)
            else:
                raise VerificationError("proof root category")
            if root in self._proof_auxiliary_digests:
                raise VerificationError("proof tensor aliases previous auxiliary digest")
            counts[root] = counts.get(root, 0) + openings
            if counts[root] > 5:
                raise VerificationError("global original/native proof opening cap")
        if not saw_original or not internal:
            raise VerificationError("original-to-internal native bridge is required")
        program = require_hex(receipt.get("program_sha256", receipt.get("graph_sha256")), "approved arithmetic/Graph digest")
        headers = {program}
        if "plan_sha256" in receipt:
            headers.add(require_hex(receipt["plan_sha256"], "approved graph packet-plan digest"))
        recorded_headers = receipt.get("reserved_digests")
        complete_headers = recorded_headers is not None or "program_sha256" in receipt
        if training or recorded_headers is not None:
            if (type(recorded_headers) is not list or not 1 <= len(recorded_headers) <= TRAINING_RESERVED_HEADERS
                    or any(type(d) is not str for d in recorded_headers)
                    or recorded_headers != sorted(set(recorded_headers))):
                raise VerificationError("actual verifier reserved-header census/order")
            headers.update(require_hex(d, "actual verified Program/header digest") for d in recorded_headers)
        # Headers must not alias any tensor/auxiliary from this or prior proofs.
        if headers & (set(self._original_root_geometry) | self._internal_proof_roots | packet_roots | self._proof_auxiliary_digests):
            raise VerificationError("verified Program/header aliases a tensor or auxiliary digest")
        reserved = self._reserved_proof_digests | self._internal_proof_roots | packet_roots | self._proof_auxiliary_digests | headers
        fresh_aux = set()
        for value in auxiliary:
            value = require_hex(value, "native proof auxiliary digest")
            if value == "0" * 64 or value in reserved or value in fresh_aux:
                raise VerificationError("native auxiliary digest reused or aliases a tensor/header root")
            fresh_aux.add(value)
        self._proof_root_counts = counts
        self._internal_proof_roots.update(internal)
        self._proof_auxiliary_digests.update(fresh_aux)
        self._reserved_proof_digests.update(headers)
        self._complete_proof_header_inventory = getattr(self, "_complete_proof_header_inventory", True) and complete_headers

    def close(self):
        if self._journal is not None:
            self._journal.close()


class PinnedComponentVerifier:
    """Execute a pinned genuine Rust verifier, never trust a supplied receipt."""
    def __init__(self, executable, expected_sha256):
        self.executable = Path(executable).resolve()
        self.sha256 = require_hex(expected_sha256, "verifier binary SHA256")

    def verify(self, binding, proof_bytes):
        if type(proof_bytes) is not bytes or not proof_bytes or len(proof_bytes) > 1 << 30:
            raise VerificationError("bounded proof bytes")
        if hashlib.sha256(self.executable.read_bytes()).hexdigest() != self.sha256:
            raise VerificationError("component verifier binary changed")
        with tempfile.TemporaryDirectory(prefix="deepseek-component-") as directory:
            path = Path(directory)
            expected, proof, receipt = path / "binding.json", path / "proof.bin", path / "receipt.json"
            expected.write_bytes(canonical_bytes(binding))
            proof.write_bytes(proof_bytes)
            subprocess.run([str(self.executable), "verify", str(expected), str(proof), str(receipt)],
                           check=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                           stderr=subprocess.PIPE, timeout=1800)
            if not receipt.is_file() or receipt.stat().st_size > 1 << 20:
                raise VerificationError("missing/bounded component verification receipt")
            receipt_bytes = receipt.read_bytes()
            def pairs(items):
                result = {}
                for key, item in items:
                    if key in result:
                        raise VerificationError("duplicate component receipt key")
                    result[key] = item
                return result
            value = json.loads(receipt_bytes, object_pairs_hook=pairs)
            # Rust receipts include an informational floating-point elapsed
            # duration. Normalize metadata only; proof fields remain exact.
            normalized_receipt = normalize_recipe(value)
            canonical_bytes(normalized_receipt)
        # Exact receipt contract is completed with the Rust verifier adapter.
        required = {"scope", "binding_sha256", "context_sha256", "proof_sha256", "program_sha256", "verified"}
        if type(value) is not dict or not required <= set(value):
            raise VerificationError("component receipt schema")
        if value["scope"] != "bounded-component" or value["verified"] is not True:
            raise VerificationError("component verification refused/scope")
        if any(value.get(key) is not False for key in ("whole_training_verified", "full_step_verified", "whole_chain_verified")):
            raise VerificationError("bounded component receipt overclaims completeness")
        if value["binding_sha256"] != hashlib.sha256(canonical_bytes(binding)).hexdigest() or value["proof_sha256"] != hashlib.sha256(proof_bytes).hexdigest():
            raise VerificationError("component receipt binding")
        require_hex(value["context_sha256"], "native-root-bound context SHA256")
        require_hex(value["program_sha256"], "approved Program SHA256")
        return {"schema": "deepseek-verified-component-v1", "binding": deepcopy(binding),
                "verifier_binary_sha256": self.sha256, "receipt": normalized_receipt,
                "receipt_sha256": hashlib.sha256(receipt_bytes).hexdigest(),
                "complete_training_verified": False,
                "scope": "genuine bounded public-word component only; not a complete step or content-to-whole-PCS bridge"}


class PinnedTracePacketVerifier:
    """Execute genuine arithmetic and original-root joins against notary inputs."""
    def __init__(self, executable, expected_sha256):
        self.executable = Path(executable).resolve(strict=True)
        self.sha256 = require_hex(expected_sha256, "approved trace verifier binary SHA256")
        if hashlib.sha256(self.executable.read_bytes()).hexdigest() != self.sha256:
            raise VerificationError("trace packet verifier executable differs from approved SHA256")

    def verify(self, expected, proof_bytes):
        if type(proof_bytes) is not bytes or not 1 <= len(proof_bytes) <= 512 << 20:
            raise VerificationError("bounded trace packet proof bytes")
        if hashlib.sha256(self.executable.read_bytes()).hexdigest() != self.sha256:
            raise VerificationError("trace packet verifier executable changed")
        expected_bytes = canonical_bytes(expected)
        with tempfile.TemporaryDirectory(prefix="deepseek-original-trace-verify-") as directory:
            path = Path(directory)
            expected_path, proof_path, receipt_path = path / "expected.json", path / "proof.bin", path / "receipt.json"
            expected_path.write_bytes(expected_bytes)
            proof_path.write_bytes(proof_bytes)
            subprocess.run([str(self.executable), "verify", str(expected_path), str(proof_path), str(receipt_path)],
                           check=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=1800)
            with receipt_path.open("rb") as stream:
                receipt_bytes = stream.read((1 << 20) + 1)
            if len(receipt_bytes) > 1 << 20:
                raise VerificationError("trace packet receipt size cap")
            def pairs(items):
                result = {}
                for key, value in items:
                    if key in result:
                        raise VerificationError("duplicate trace packet receipt key")
                    result[key] = value
                return result
            value = json.loads(receipt_bytes, object_pairs_hook=pairs)
            normalized = normalize_recipe(value)
            canonical_bytes(normalized)
        if (type(value) is not dict or value.get("schema") != "deepseek-original-trace-packet-receipt-v1"
                or value.get("scope") != "bounded-original-trace-packet" or value.get("verified") is not True
                or value.get("bridge_verified") is not True):
            raise VerificationError("genuine original-root arithmetic/bridge receipt required")
        if any(value.get(key) is not False for key in ("whole_training_verified", "full_step_verified", "whole_chain_verified")):
            raise VerificationError("bounded original-trace packet overclaims completeness")
        if value.get("expected_sha256") != hashlib.sha256(expected_bytes).hexdigest() or value.get("proof_sha256") != hashlib.sha256(proof_bytes).hexdigest():
            raise VerificationError("trace packet receipt/expected-record/proof binding")
        for key in ("packet_kind", "projection", "count"):
            if canonical_bytes(value.get(key)) != canonical_bytes(expected[key]):
                raise VerificationError("trace packet receipt approved geometry")
        require_hex(value.get("program_sha256"), "approved trace packet Program SHA256")
        return {"schema": "deepseek-verified-original-trace-packet-v1", "scope": "bounded-original-trace-packet",
                "expected": deepcopy(expected), "verifier_binary_sha256": self.sha256, "receipt": normalized,
                "receipt_sha256": hashlib.sha256(receipt_bytes).hexdigest(), "complete_training_verified": False}


class PinnedNativeKernelVerifier:
    """Snapshot a public proof stream, then invoke its pinned independent reader."""
    def __init__(self, executable, expected_sha256):
        self.executable = Path(executable).resolve(strict=True)
        self.sha256 = require_hex(expected_sha256, "approved native-kernel verifier SHA256")
        if hashlib.sha256(self.executable.read_bytes()).hexdigest() != self.sha256:
            raise VerificationError("native kernel verifier binary differs from approved SHA256")

    def verify(self, expected, proof_path, *, frame=None, on_verified=None):
        import stat
        if hashlib.sha256(self.executable.read_bytes()).hexdigest() != self.sha256:
            raise VerificationError("native kernel verifier executable changed")
        expected_bytes = canonical_bytes(expected)
        maximum = expected["stream_limits"]["max_total_bytes"]
        if type(maximum) is not int or maximum != 512 << 20:
            raise VerificationError("approved native stream byte cap")
        with tempfile.TemporaryDirectory(prefix="deepseek-native-stream-verify-") as directory:
            temporary = Path(directory)
            snapshot, statement, receipt = temporary / "proof.bin", temporary / "expected.json", temporary / "receipt.json"
            statement.write_bytes(expected_bytes)
            descriptor = os.open(proof_path, os.O_RDONLY | os.O_NONBLOCK)
            with os.fdopen(descriptor, "rb") as source:
                info = os.fstat(source.fileno())
                if not stat.S_ISREG(info.st_mode):
                    raise VerificationError("native proof source must be a regular file")
                offset, length, declared_sha = (0, info.st_size, None) if frame is None else frame
                if (type(offset) is not int or offset < 0 or type(length) is not int or not 1 <= length <= maximum
                        or offset + length > info.st_size):
                    raise VerificationError("native proof source frame bounds")
                source.seek(offset)
                proof_hash = hashlib.sha256()
                remaining = length
                handle = os.open(snapshot, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                with os.fdopen(handle, "wb") as out:
                    while remaining:
                        chunk = source.read(min(1 << 20, remaining))
                        if not chunk:
                            raise VerificationError("truncated native proof source")
                        out.write(chunk); proof_hash.update(chunk); remaining -= len(chunk)
                    if frame is None and source.read(1):
                        raise VerificationError("native proof source changed during snapshot")
                    out.flush(); os.fsync(out.fileno())
                proof_sha = proof_hash.hexdigest()
                if declared_sha is not None and proof_sha != require_hex(declared_sha, "native journal proof SHA256"):
                    raise VerificationError("native journal stream digest changed")
            subprocess.run([str(self.executable), "verify", str(statement), str(snapshot), str(receipt)],
                           check=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=1800)
            with receipt.open("rb") as stream:
                receipt_bytes = stream.read((1 << 20) + 1)
            if len(receipt_bytes) > 1 << 20:
                raise VerificationError("native kernel receipt size cap")
            value = strict_loads(receipt_bytes)
            if (type(value) is not dict or value.get("schema") != "deepseek-original-native-kernel-receipt-v1"
                    or value.get("scope") != "bounded-original-native-kernel" or value.get("verified") is not True
                    or value.get("bridge_verified") is not True or value.get("streamed_events_verified") is not True
                    or value.get("actual_stream_bytes_verified") is not True):
                raise VerificationError("genuine original-native streamed kernel proof required")
            if any(value.get(key) is not False for key in ("whole_training_verified", "full_step_verified", "whole_chain_verified",
                    "all_trace_verified", "raw_code_and_i64_capture_bridge_verified", "end_to_end_zero_knowledge_claim")):
                raise VerificationError("native kernel proof overclaims completeness/privacy")
            if (value.get("expected_sha256") != hashlib.sha256(expected_bytes).hexdigest()
                    or value.get("proof_sha256") != proof_sha or type(value.get("proof_bytes")) is not int
                    or value["proof_bytes"] != length or value.get("kernel_id") != expected["kernel_id"]):
                raise VerificationError("native kernel receipt stream/expected-record binding")
            if (type(value.get("anchors_verified")) is not int or value["anchors_verified"] != 35
                    or type(value.get("captured_intermediate_claims_verified")) is not int
                    or value["captured_intermediate_claims_verified"] != 19):
                raise VerificationError("native kernel captured-cell census")
            require_hex(value.get("graph_sha256"), "approved native Graph digest")
            require_hex(value.get("plan_sha256"), "approved native packet plan digest")
            result = {"schema": "deepseek-verified-original-native-kernel-v1", "scope": "bounded-original-native-kernel",
                "expected": deepcopy(expected), "verifier_binary_sha256": self.sha256, "receipt": value,
                "receipt_sha256": hashlib.sha256(receipt_bytes).hexdigest(), "complete_training_verified": False}
            if on_verified is not None:
                on_verified(snapshot, result)
            return result


TRAINING_RECEIPT_BYTES = 384 << 20
TRAINING_AUDIT_ITEMS = 1 << 20
TRAINING_AUXILIARY_ITEMS = 1 << 21
TRAINING_RESERVED_HEADERS = 1 << 17
TRAINING_VERIFY_TIMEOUT = 48 * 3600


def _training_receipt_loads(data):
    """Whole-only bounded public audit JSON; ordinary record caps stay intact."""
    if len(data) > TRAINING_RECEIPT_BYTES:
        raise VerificationError("training receipt byte cap")
    def pairs(items):
        value = {}
        for key, item in items:
            if key in value:
                raise VerificationError("duplicate training receipt JSON key")
            value[key] = item
        return value
    def reject(_):
        raise VerificationError("training receipt forbids floats/constants")
    value = json.loads(data, object_pairs_hook=pairs, parse_float=reject, parse_constant=reject)
    remaining = 12 * TRAINING_AUDIT_ITEMS
    def visit(item, depth=0):
        nonlocal remaining
        remaining -= 1
        if remaining < 0 or depth > 32:
            raise VerificationError("training receipt node/depth cap")
        if item is None or type(item) is bool:
            return
        if type(item) is int and -(1 << 63) <= item < 1 << 64:
            return
        if type(item) is str and len(item.encode("utf8")) <= 16 << 20:
            return
        if type(item) is list and len(item) <= TRAINING_AUXILIARY_ITEMS:
            for child in item: visit(child, depth + 1)
            return
        if type(item) is dict and len(item) <= 1 << 16 and all(type(k) is str for k in item):
            for key, child in item.items():
                visit(key, depth + 1); visit(child, depth + 1)
            return
        raise VerificationError("training receipt JSON schema cap/type")
    visit(value)
    return value


def _required_training_components():
    ids = ["state.rng.step1", "state.rng.step2", "state.public.step1", "state.public.step2",
           "state.private-copies.step1", "state.private-copies.step2", "state.storage.step1",
           "state.storage.step2", "state.initial-moments-zero"]
    for step in (1, 2):
        ids.extend(f"numeric.native{i:02}.step{step}" for i in range(47))
        ids.extend(f"numeric.projection{i}.step{step}" for i in range(7))
        ids.append(f"numeric.optimizer792.step{step}")
    return ids


class PinnedTrainingStreamVerifier:
    """Independent actual-byte verification of the fixed required119 stream.

    Public audits are bounded metadata; proof payload is copied in1MiB chunks.
    Neither producer receipts nor metadata flags authorize acceptance.
    """
    def __init__(self, executable, expected_sha256):
        self.executable = Path(executable).resolve(strict=True)
        self.sha256 = require_hex(expected_sha256, "approved training verifier SHA256")
        if hashlib.sha256(self.executable.read_bytes()).hexdigest() != self.sha256:
            raise VerificationError("training verifier binary differs from approved SHA256")

    def verify(self, expected, proof_path, *, frame=None, on_verified=None):
        import stat
        if hashlib.sha256(self.executable.read_bytes()).hexdigest() != self.sha256:
            raise VerificationError("training verifier executable changed")
        if canonical_bytes(expected) != canonical_bytes(training_stream_expected(expected["registration"], expected["records"])):
            raise VerificationError("training expected canonical accepted-history envelope")
        policy = training_stream_policy(expected["registration"]["objects"]["recipe"]["profile"])
        if policy["verifier_sha256"] != self.sha256:
            raise VerificationError("training verifier differs from registered policy pin")
        expected_bytes = canonical_bytes(expected)
        with tempfile.TemporaryDirectory(prefix="deepseek-required-training-verify-") as directory:
            temporary = Path(directory)
            snapshot, statement, receipt = temporary / "proof.bin", temporary / "expected.json", temporary / "receipt.json"
            statement.write_bytes(expected_bytes)
            descriptor = os.open(proof_path, os.O_RDONLY | os.O_NONBLOCK)
            with os.fdopen(descriptor, "rb") as source:
                info = os.fstat(source.fileno())
                if not stat.S_ISREG(info.st_mode):
                    raise VerificationError("training proof source must be a regular file")
                offset, length, declared_sha = (0, info.st_size, None) if frame is None else frame
                if (type(offset) is not int or offset < 0 or type(length) is not int
                        or not 1 <= length <= TRAINING_STREAM_BYTES or offset + length > info.st_size):
                    raise VerificationError("training proof source frame bounds")
                source.seek(offset)
                proof_hash, remaining = hashlib.sha256(), length
                handle = os.open(snapshot, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                with os.fdopen(handle, "wb") as out:
                    while remaining:
                        chunk = source.read(min(1 << 20, remaining))
                        if not chunk:
                            raise VerificationError("truncated training proof source")
                        out.write(chunk); proof_hash.update(chunk); remaining -= len(chunk)
                    if frame is None and source.read(1):
                        raise VerificationError("training proof changed during snapshot")
                    out.flush(); os.fsync(out.fileno())
                proof_sha = proof_hash.hexdigest()
                if declared_sha is not None and proof_sha != require_hex(declared_sha, "training journal proof SHA256"):
                    raise VerificationError("training journal stream digest changed")
            subprocess.run([str(self.executable), "verify", str(statement), str(snapshot), str(receipt)],
                check=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=TRAINING_VERIFY_TIMEOUT)
            with receipt.open("rb") as stream:
                receipt_bytes = stream.read(TRAINING_RECEIPT_BYTES + 1)
            value = _training_receipt_loads(receipt_bytes)
            _require_declared_training_scope(value)
            if (value.get("expected_sha256") != hashlib.sha256(expected_bytes).hexdigest()
                    or value.get("proof_sha256") != proof_sha or type(value.get("proof_bytes")) is not int or value["proof_bytes"] != length):
                raise VerificationError("training receipt actual stream/accepted-history binding")
            require_hex(value.get("graph_sha256"), "approved training bundle digest")
            require_hex(value.get("plan_sha256"), "approved training plan digest")
            result = {"receipt": value, "receipt_sha256": hashlib.sha256(receipt_bytes).hexdigest(),
                      "verifier_binary_sha256": self.sha256, "complete_training_verified": False}
            if on_verified is not None:
                on_verified(snapshot, result)
            return result


class RegistryProcessClient:
    """A separate stdlib verifier process owns the durable record journal."""
    def __init__(self, *, recipe_path, data_dir, source_shard, journal_path, python=None, environment=None,
                 expected_source_hashes=None, trace_packet_verifier=None, trace_packet_sha256=None,
                 native_kernel_verifier=None, native_kernel_sha256=None,
                 training_stream_verifier=None, training_stream_sha256=None):
        configured_recipe = json.loads(Path(recipe_path).read_text())
        self._trace_policy = None
        if "trace_protocol" in configured_recipe:
            self._trace_policy = sys.modules[recipe_payload.__module__]._trace_module().trace_policy(configured_recipe)
        observed = _source_fingerprints(self._trace_policy is not None)
        if expected_source_hashes is not None:
            if type(expected_source_hashes) is not dict or set(expected_source_hashes) != set(observed):
                raise VerificationError("notary source pin inventory")
            for value in expected_source_hashes.values():
                require_hex(value, "notary source SHA256")
            if canonical_bytes(expected_source_hashes) != canonical_bytes(observed):
                raise VerificationError("notary source differs from independently approved pins")
        self.source_sha256 = deepcopy(observed)
        command = [str(python or sys.executable), str(Path(__file__).resolve()),
            "--serve", "--recipe", str(recipe_path), "--data-dir", str(data_dir),
            "--source-shard", str(source_shard), "--journal", str(journal_path)]
        if (trace_packet_verifier is None) != (trace_packet_sha256 is None):
            raise VerificationError("both trace verifier executable and approved binary SHA256 are required")
        if trace_packet_verifier is not None:
            command += ["--trace-packet-verifier", str(trace_packet_verifier), "--trace-packet-sha256", require_hex(trace_packet_sha256)]
        if (native_kernel_verifier is None) != (native_kernel_sha256 is None):
            raise VerificationError("native kernel verifier executable/SHA256 pair required")
        if native_kernel_verifier is not None:
            if configured_recipe.get("native_kernel_verifier_sha256") != native_kernel_sha256:
                raise VerificationError("native kernel verifier differs from approved recipe pin")
            command += ["--native-kernel-verifier", str(native_kernel_verifier), "--native-kernel-sha256", require_hex(native_kernel_sha256)]
        if (training_stream_verifier is None) != (training_stream_sha256 is None):
            raise VerificationError("training stream verifier executable/SHA256 pair required")
        if training_stream_verifier is not None:
            policy = training_stream_policy(configured_recipe)
            if policy is None or policy["verifier_sha256"] != training_stream_sha256:
                raise VerificationError("training stream verifier differs from approved recipe pin")
            command += ["--training-stream-verifier", str(training_stream_verifier), "--training-stream-sha256", require_hex(training_stream_sha256)]
        self._process = subprocess.Popen(command,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            env=environment, bufsize=0)
        self._registration = None
        self._state = None
        self._records = []
        self._issued = []
        status = self._request("status", None)
        if canonical_bytes(status.get("source_sha256")) != canonical_bytes(observed):
            self.close()
            raise VerificationError("independent notary loaded different source files")
        self._registration, self._records, self._state = status["registration"], status["records"], status["state"]

    @property
    def state(self):
        return deepcopy(self._state)

    @property
    def records(self):
        return deepcopy(self._records)

    @property
    def registration(self):
        return deepcopy(self._registration)

    def _request(self, operation, payload):
        if self._process.poll() is not None:
            raise VerificationError("independent notary process exited")
        view = memoryview(canonical_bytes({"operation": operation, "payload": payload}) + b"\n")
        while view:
            written = self._process.stdin.write(view)
            if not written:
                raise VerificationError("notary transport write failed")
            view = view[written:]
        self._process.stdin.flush()
        line = self._process.stdout.readline((16 << 20) + 1)
        if not line.endswith(b"\n") or len(line) > 16 << 20:
            raise VerificationError("notary reply truncated or oversized")
        result = strict_loads(line)
        if type(result) is not dict or result.get("ok") is not True or set(result) != {"ok", "result"}:
            raise VerificationError("independent notary refused: " + str(result.get("error", "reply schema")))
        return result["result"]

    def register(self, registration):
        receipt = self._request("register", registration)
        self._registration = deepcopy(registration)
        self._state = {name: deepcopy(registration["objects"][name]) for name in PUBLIC_STATE_NAMES}
        self._issued.append(deepcopy(receipt))
        return receipt

    def expected_batch(self):
        return self._request("expected-batch", None)

    def trace_packet_expected(self, step, packet_kind, *, projection=0, count=8):
        return self._request("trace-packet-expected", {"step": step, "packet_kind": packet_kind, "projection": projection, "count": count})

    def verify_trace_packet(self, step, packet_kind, proof_path, *, projection=0, count=8):
        return self._request("verify-trace-packet", {"step": step, "packet_kind": packet_kind, "proof_path": str(proof_path),
                                                    "projection": projection, "count": count})

    def native_kernel_expected(self, step, kernel_id="input-rms-forward-row0-v1"):
        return self._request("native-kernel-expected", {"step": step, "kernel_id": kernel_id})

    def verify_native_kernel(self, step, kernel_id, proof_path):
        return self._request("verify-native-kernel", {"step": step, "kernel_id": kernel_id, "proof_path": str(proof_path)})

    def training_stream_expected(self):
        return self._request("training-stream-expected", None)

    def verify_training_stream(self, proof_path):
        return self._request("verify-training-stream", {"proof_path": str(proof_path)})

    def append_step(self, record):
        receipt = self._request("append-step", record)
        self._records.append(deepcopy(record))
        self._state = deepcopy(record["outgoing_state"])
        self._issued.append(deepcopy(receipt))
        return receipt

    def check_receipt(self, receipt, *, kind, artifact_digest, step=0):
        # Authenticated by the dedicated child pipe, then matched exactly; no
        # caller-supplied success dictionary can substitute for that reply.
        if not self._issued or canonical_bytes(receipt) != canonical_bytes(self._issued[-1]):
            raise VerificationError("receipt was not emitted by this independent notary")
        expected = {"kind": kind, "artifact_digest": artifact_digest, "step": step,
                    "registration_digest": digest(self._registration), "run_id": self._registration["run_id"],
                    "proof_status": "pending"}
        expected["verifier_source_digest"] = digest(self.source_sha256)
        if self._trace_policy is not None:
            expected["trace_layout_sha256"] = self._trace_policy["layout_sha256"]
            expected["capture_mode"] = self._trace_policy["capture_mode"]
        if any(receipt.get(key) != value for key, value in expected.items()):
            raise VerificationError("independent notary receipt context")
        require_hex(receipt.get("authenticator"), "notary authenticator")

    def finish_training(self, *args, **kwargs):
        if args or kwargs:
            raise VerificationError("finish_training accepts no flags or supplied receipts")
        value = self._request("finish-training", None)
        if (type(value) is not dict or value.get("schema") != "deepseek-declared-training-acceptance-v1"
                or value.get("scope") != DECLARED_TRAINING_SCOPE or value.get("relation_id") != DECLARED_TRAINING_RELATION
                or value.get("kind") != "declared-training-verified" or value.get("proof_status") != "verified-declared-relation"
                or any(value.get(key) is not True for key in ("declared_training_relation_verified", "independent_verification",
                    "actual_stream_bytes_verified", "required_interfaces_closed", "full_step_verified", "whole_chain_verified", "whole_training_verified"))
                or any(value.get(key) is not False for key in ("all_trace_verified", "raw_code_and_i64_capture_bridge_verified",
                                                              "seed_to_w0_verified", "end_to_end_zero_knowledge_claim"))):
            raise VerificationError("notary has not accepted the complete declared two-step relation")
        expected = training_stream_expected(self._registration, self._records)
        policy = training_stream_policy(self._registration["objects"]["recipe"]["profile"])
        if (value.get("expected_sha256") != hashlib.sha256(canonical_bytes(expected)).hexdigest()
                or value.get("run_id") != self._registration["run_id"]
                or value.get("registration_digest") != digest(self._registration)
                or value.get("record_digests") != [digest(r) for r in self._records]
                or value.get("verifier_binary_sha256") != policy["verifier_sha256"]
                or value.get("verifier_source_digest") != digest(self.source_sha256)
                or value.get("final_state_roots") != self._records[-1]["outgoing_roots"]
                or type(value.get("proof_bytes")) is not int or not 1 <= value["proof_bytes"] <= TRAINING_STREAM_BYTES):
            raise VerificationError("final declared relation differs from this accepted history/configuration")
        for key in ("proof_sha256", "receipt_sha256", "authenticator"):
            require_hex(value.get(key), "final training " + key)
        return deepcopy(value)

    def close(self):
        if self._process.stdin:
            self._process.stdin.close()
        try:
            code = self._process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self._process.kill()
            self._process.wait()
            raise VerificationError("notary process did not exit")
        finally:
            for stream in (self._process.stdout, self._process.stderr):
                if stream:
                    stream.close()
        if code != 0:
            raise VerificationError("notary process failed")

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def execute_registered_training(verifier, registration, train_callback, *, initial_state, commitments, trace_builder=None):
    """Run callbacks only after a genuine notary receipt; all proofs pending."""
    retained = validate_state(initial_state)
    incoming_private = deepcopy(registration["private_commitments"])
    commitments.authenticate_state(retained, incoming_private)
    profile = registration["objects"]["recipe"]["profile"]
    trace = sys.modules[recipe_payload.__module__]._trace_module() if "trace_protocol" in profile else None
    policy = trace.trace_policy(profile) if trace is not None else None
    if (policy is not None) != (trace_builder is not None):
        raise VerificationError("trace policy requires exactly one approved private trace builder")
    receipt = verifier.register(registration)
    verifier.check_receipt(receipt, kind="registration-recorded", artifact_digest=digest(registration))
    captures, receipts = [], [receipt]
    for step in (1, 2):
        incoming = deepcopy(retained)
        batch = verifier.expected_batch()
        outgoing, capture = train_callback(deepcopy(incoming), deepcopy(batch))
        outgoing = validate_state(outgoing)
        outgoing_private = commitments.commit_state(outgoing)
        previous = digest(verifier.records[-1]) if verifier.records else digest(registration)
        descriptor = None
        if policy is not None:
            private_trace = trace_builder(capture)
            header = trace.make_trace_header(registration, previous, step,
                state_roots(incoming, incoming_private), state_roots(outgoing, outgoing_private), object_root("batch", batch), policy)
            descriptor = commitments.commit_trace(header, policy, private_trace)
        record = build_step_record(registration, previous, step, incoming, batch, outgoing,
                                   incoming_private=incoming_private, outgoing_private=outgoing_private, trace_commitment=descriptor)
        receipt = verifier.append_step(record)
        verifier.check_receipt(receipt, kind="step-recorded", artifact_digest=digest(record), step=step)
        captures.append(capture)
        receipts.append(receipt)
        retained, incoming_private = outgoing, outgoing_private
    return {"registration": deepcopy(registration), "records": verifier.records,
            "receipts": receipts, "captures": captures, "proof_status": "pending",
            "complete_training_verified": False}


def serve(args):
    data = _data_module()
    recipe = json.loads(Path(args.recipe).read_text())
    dataset = data.load_public_dataset(data_dir=Path(args.data_dir), source_shard=Path(args.source_shard))
    adapter = None
    if (args.trace_packet_verifier is None) != (args.trace_packet_sha256 is None):
        raise VerificationError("trace verifier executable/SHA256 pair required")
    if args.trace_packet_verifier is not None:
        adapter = PinnedTracePacketVerifier(args.trace_packet_verifier, args.trace_packet_sha256)
    native_adapter = None
    if (args.native_kernel_verifier is None) != (args.native_kernel_sha256 is None):
        raise VerificationError("native kernel verifier executable/SHA256 pair required")
    if args.native_kernel_verifier is not None:
        if recipe.get("native_kernel_verifier_sha256") != args.native_kernel_sha256:
            raise VerificationError("native kernel verifier differs from approved recipe pin")
        native_adapter = PinnedNativeKernelVerifier(args.native_kernel_verifier, args.native_kernel_sha256)
    training_adapter = None
    if (args.training_stream_verifier is None) != (args.training_stream_sha256 is None):
        raise VerificationError("training stream verifier executable/SHA256 pair required")
    if args.training_stream_verifier is not None:
        policy = training_stream_policy(recipe)
        if policy is None or policy["verifier_sha256"] != args.training_stream_sha256:
            raise VerificationError("training stream verifier differs from approved recipe pin")
        training_adapter = PinnedTrainingStreamVerifier(args.training_stream_verifier, args.training_stream_sha256)
    verifier = RegistryVerifier(recipe, dataset, journal_path=args.journal, trace_packet_verifier=adapter,
                                native_kernel_verifier=native_adapter, training_stream_verifier=training_adapter)
    while True:
        line = sys.stdin.buffer.readline((16 << 20) + 1)
        if not line:
            break
        try:
            if len(line) > 16 << 20 or not line.endswith(b"\n"):
                raise VerificationError("notary request bounded framing")
            request = strict_loads(line)
            if type(request) is not dict or set(request) != {"operation", "payload"}:
                raise VerificationError("request schema")
            operation, payload = request["operation"], request["payload"]
            if operation == "register":
                response = verifier.register(payload)
            elif operation == "append-step":
                response = verifier.append_step(payload)
            elif operation == "expected-batch" and payload is None:
                response = verifier.expected_batch()
            elif operation in ("trace-packet-expected", "verify-trace-packet"):
                keys = {"step", "packet_kind", "projection", "count"}
                if operation == "verify-trace-packet": keys.add("proof_path")
                if type(payload) is not dict or set(payload) != keys:
                    raise VerificationError("trace packet request fields")
                if operation == "trace-packet-expected":
                    response = verifier.trace_packet_expected(payload["step"], payload["packet_kind"], projection=payload["projection"], count=payload["count"])
                else:
                    proof = Path(payload["proof_path"])
                    with proof.open("rb") as stream:
                        proof_bytes = stream.read((512 << 20) + 1)
                    response = verifier.verify_trace_packet(payload["step"], payload["packet_kind"], proof_bytes,
                                                            projection=payload["projection"], count=payload["count"])
            elif operation in ("native-kernel-expected", "verify-native-kernel"):
                keys = {"step", "kernel_id"} | ({"proof_path"} if operation == "verify-native-kernel" else set())
                if type(payload) is not dict or set(payload) != keys:
                    raise VerificationError("native kernel request fields")
                response = (verifier.native_kernel_expected(payload["step"], payload["kernel_id"]) if operation == "native-kernel-expected"
                            else verifier.verify_native_kernel(payload["step"], payload["kernel_id"], payload["proof_path"]))
            elif operation == "training-stream-expected" and payload is None:
                response = verifier.training_stream_expected()
            elif operation == "verify-training-stream":
                if type(payload) is not dict or set(payload) != {"proof_path"}:
                    raise VerificationError("training stream request fields")
                response = verifier.verify_training_stream(payload["proof_path"])
            elif operation == "finish-training":
                if payload is not None:
                    raise VerificationError("finish-training accepts no supplied flags or receipts")
                response = verifier.finish_training()
            elif operation == "status" and payload is None:
                declared = verifier._current_declared_training_summary()
                response = {"registration": verifier.registration, "records": verifier.records,
                            "state": verifier.state, "source_sha256": verifier._source_sha256,
                            "proof_attempt_aborted": verifier._poisoned and verifier._proof_audit_started,
                            "scope": DECLARED_TRAINING_SCOPE if declared is not None else "pending",
                            "declared_training_relation_verified": declared is not None,
                            "proof_status": "verified-declared-relation" if declared is not None else "pending",
                            "complete_training_verified": declared is not None}
            else:
                raise VerificationError("unsupported operation")
            result = {"ok": True, "result": response}
        except Exception as error:
            result = {"ok": False, "error": str(error), "complete_training_verified": False}
        sys.stdout.buffer.write(canonical_bytes(result) + b"\n")
        sys.stdout.buffer.flush()
    verifier.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serve", action="store_true", required=True)
    parser.add_argument("--recipe", required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--source-shard", required=True)
    parser.add_argument("--journal", required=True)
    parser.add_argument("--trace-packet-verifier")
    parser.add_argument("--trace-packet-sha256")
    parser.add_argument("--native-kernel-verifier")
    parser.add_argument("--native-kernel-sha256")
    parser.add_argument("--training-stream-verifier")
    parser.add_argument("--training-stream-sha256")
    serve(parser.parse_args())


if __name__ == "__main__":
    main()
