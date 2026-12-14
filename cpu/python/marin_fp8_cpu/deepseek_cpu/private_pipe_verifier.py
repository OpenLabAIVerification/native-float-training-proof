"""Trusted recorder-side verifier channel, configured before training.

The prover receives only the pipe's write end. A result can arrive only over
the recorder's own pinned verifier-child stdout; no RPC accepts a verdict.
"""
from copy import deepcopy
import fcntl
import hashlib
import os
from pathlib import Path
import selectors
import stat
import subprocess
import time

try:
    from .private_registration import (approved_executable, canonical_bytes, strict_loads,
        hex_digest, public_digest, validate_registration, validate_step_record,
        REQUIRED_TRAINING_POLICY)
except ImportError:
    from private_registration import (approved_executable, canonical_bytes, strict_loads,
        hex_digest, public_digest, validate_registration, validate_step_record,
        REQUIRED_TRAINING_POLICY)

MAX_SUMMARY_BYTES = 1 << 20
FINISH_TIMEOUT_SECONDS = 120


class PrivatePipeError(ValueError):
    pass


def _fail():
    raise PrivatePipeError("private training verification channel rejected")


def checked_configuration(executable, expected_sha256, input_fd):
    """Validate only the trusted startup read end and approved binary identity."""
    try:
        executable = approved_executable(executable, expected_sha256)
        if (type(input_fd) is not int or input_fd < 3
                or not stat.S_ISFIFO(os.fstat(input_fd).st_mode)
                or fcntl.fcntl(input_fd, fcntl.F_GETFL) & os.O_ACCMODE != os.O_RDONLY):
            _fail()
        return executable, hex_digest(expected_sha256), input_fd
    except Exception:
        _fail()


def training_expected(history):
    """Called with the recorder's retained history, never a prover's pins."""
    try:
        if (type(history) is not dict or set(history) != {"schema", "authority", "registration", "records",
                "whole_training_verified", "end_to_end_zero_knowledge_claim"}
                or history["schema"] != "tiny792-private-approved-history-v1"
                or history["whole_training_verified"] is not False
                or history["end_to_end_zero_knowledge_claim"] is not False):
            _fail()
        registration = validate_registration(history["registration"])
        policy = registration["protocol"].get("training_policy")
        if canonical_bytes(policy) != canonical_bytes(REQUIRED_TRAINING_POLICY):
            _fail()
        records = history["records"]
        if type(records) is not list or len(records) != 2:
            _fail()
        checked = []
        for record in records:
            checked.append(validate_step_record(registration, checked, record))
        authority = {"registration_digest": public_digest(registration),
                     "record_digests": [public_digest(record) for record in checked]}
        if canonical_bytes(history["authority"]) != canonical_bytes(authority):
            _fail()
    except Exception:
        _fail()
    return {"schema": "tiny792-private126-required-training-expected-v1",
            "authority": deepcopy(history["authority"]),
            "registration": deepcopy(history["registration"]),
            "records": deepcopy(history["records"]),
            "limits": {"max_total_bytes": 1 << 41, "max_events": 1 << 20}}


_SUMMARY_FIELDS = frozenset((
    "schema", "scope", "relation_id", "expected_sha256", "graph_sha256", "plan_sha256",
    "proof_sha256", "proof_bytes", "required_components", "required_interfaces_closed",
    "events_verified", "arithmetic_packets_verified", "anchors_verified", "opening_charge_items",
    "auxiliary_digest_items", "reserved_digest_items", "audit_bounds", "independent_verification",
    "actual_stream_bytes_verified", "physical_EOF_verified", "declared_training_relation_verified",
    "whole_training_verified", "full_step_verified", "whole_chain_verified", "all_trace_verified",
    "raw_code_and_i64_capture_bridge_verified", "seed_to_w0_verified", "end_to_end_zero_knowledge_claim"))


def _checked_reader_summary(value, expected_sha256):
    """Schema check only, after bytes arrive from our own pinned child."""
    if type(value) is not dict or set(value) != _SUMMARY_FIELDS:
        _fail()
    if (value["schema"] != "tiny792-private126-required-training-reader-summary-v1"
            or value["scope"] != "declared-private-two-step-training-relation"
            or value["relation_id"] != "tiny792-private-s8-fp32-given-W0-two-step-custom-vjp-v2"
            or type(value["required_components"]) is not int or value["required_components"] != 126
            or value["expected_sha256"] != expected_sha256):
        _fail()
    for name in ("expected_sha256", "graph_sha256", "plan_sha256", "proof_sha256"):
        hex_digest(value[name])
    for name in ("required_interfaces_closed", "independent_verification", "actual_stream_bytes_verified",
                 "physical_EOF_verified", "declared_training_relation_verified", "whole_training_verified",
                 "full_step_verified", "whole_chain_verified"):
        if value[name] is not True:
            _fail()
    for name in ("all_trace_verified", "raw_code_and_i64_capture_bridge_verified",
                 "seed_to_w0_verified", "end_to_end_zero_knowledge_claim"):
        if value[name] is not False:
            _fail()
    for name, cap in (("proof_bytes", 1 << 41), ("events_verified", 1 << 20),
                      ("arithmetic_packets_verified", 65536), ("anchors_verified", 1 << 20),
                      ("opening_charge_items", 1 << 20), ("auxiliary_digest_items", 1 << 21),
                      ("reserved_digest_items", 1 << 17)):
        if type(value[name]) is not int or not 0 < value[name] <= cap:
            _fail()
    bounds = value["audit_bounds"]
    caps = {"native_response_upper_bound": 1 << 20, "charged_root_upper_bound": 1 << 20,
            "auxiliary_digest_upper_bound": 1 << 21, "reserved_digest_upper_bound": 1 << 17,
            "compact_receipt_byte_upper_bound": 384 << 20}
    if type(bounds) is not dict or set(bounds) != set(caps):
        _fail()
    if any(type(bounds[k]) is not int or not 0 < bounds[k] <= cap for k, cap in caps.items()):
        _fail()
    for item, bound in (("opening_charge_items", "charged_root_upper_bound"),
                        ("auxiliary_digest_items", "auxiliary_digest_upper_bound"),
                        ("reserved_digest_items", "reserved_digest_upper_bound")):
        if value[item] > bounds[bound]:
            _fail()
    return deepcopy(value)


class RecorderTrainingVerifier:
    """Owns the recorder's inherited read FD; only the prover owns the write end."""
    def __init__(self, directory, directory_fd, executable, expected_sha256, input_fd):
        self._process = None
        self._input_fd = None
        self._expected_sha256 = None
        self._result = None
        self._started = False
        self._finished = False
        try:
            self._executable, self._binary_sha256, self._input_fd = checked_configuration(
                executable, expected_sha256, input_fd)
            self._directory = Path(directory)
            self._directory_fd = directory_fd
        except Exception:
            _fail()

    def start(self, history):
        if self._started or self._input_fd is None:
            _fail()
        self._started = True
        try:
            expected = training_expected(history)
            raw = canonical_bytes(expected)
            self._expected_sha256 = hashlib.sha256(raw).hexdigest()
            name = "training.expected.public.json"
            fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                         0o600, dir_fd=self._directory_fd)
            with os.fdopen(fd, "wb") as stream:
                info = os.fstat(stream.fileno())
                if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
                        or info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) != 0o600):
                    _fail()
                stream.write(raw)
                stream.flush()
                os.fsync(stream.fileno())
            os.fsync(self._directory_fd)
            named = os.stat(self._directory, follow_symlinks=False)
            retained = os.fstat(self._directory_fd)
            if (not stat.S_ISDIR(named.st_mode)
                    or (named.st_dev, named.st_ino) != (retained.st_dev, retained.st_ino)):
                _fail()
            # Recheck our trusted startup pin immediately before the launch.
            approved_executable(self._executable, self._binary_sha256)
            self._process = subprocess.Popen(
                [str(self._executable), str(self._directory / name), "-"],
                stdin=self._input_fd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        except Exception:
            self.close()
            _fail()
        finally:
            if self._input_fd is not None:
                os.close(self._input_fd)
                self._input_fd = None
        return {"schema": "tiny792-private-verifier-started-v1", "expected_sha256": self._expected_sha256,
                "whole_training_verified": False}

    def finish(self):
        if self._process is None or self._finished:
            _fail()
        self._finished = True
        try:
            deadline = time.monotonic() + FINISH_TIMEOUT_SECONDS
            output = bytearray()
            with selectors.DefaultSelector() as selector:
                selector.register(self._process.stdout, selectors.EVENT_READ)
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0 or not selector.select(remaining):
                        _fail()
                    chunk = os.read(self._process.stdout.fileno(),
                                    min(65536, MAX_SUMMARY_BYTES + 1 - len(output)))
                    if not chunk:
                        break
                    output.extend(chunk)
                    if len(output) > MAX_SUMMARY_BYTES:
                        _fail()
            self._process.wait(timeout=max(0.001, deadline - time.monotonic()))
            if self._process.returncode != 0:
                self._result = {"schema": "tiny792-private-verifier-rejected-v1",
                                "status": "rejected", "verified": False,
                                "expected_sha256": self._expected_sha256, "whole_training_verified": False}
            else:
                self._result = _checked_reader_summary(strict_loads(bytes(output)), self._expected_sha256)
        except Exception:
            self.close()
            _fail()
        return deepcopy(self._result)

    def close(self):
        if self._input_fd is not None:
            os.close(self._input_fd)
            self._input_fd = None
        if self._process is not None:
            if self._process.poll() is None:
                self._process.terminate()
                try:
                    self._process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    self._process.kill(); self._process.wait()
            if self._process.stdout:
                self._process.stdout.close()
