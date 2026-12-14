"""Independent public-only recorder for the new private registration schema.

The recorder validates typed commitment history and durably records it. It does
not inspect a source shard, private recipe, token batch, checkpoint, or capture,
and its commitment receipts never claim training acceptance. Optional complete
verification is configured before training and uses only its own pinned child.
"""
from __future__ import annotations

from copy import deepcopy
import argparse
import hashlib
import hmac
import os
from pathlib import Path
import secrets
import stat
import subprocess
import sys

try:
    from .private_registration import (PrivateRegistrationError, RECEIPT_SCHEMA, canonical_bytes,
        strict_loads, public_digest, validate_registration, validate_step_record, MAX_PUBLIC_BYTES)
    from .private_fixture import _absolute_path, _open_directory
except ImportError:
    from private_registration import (PrivateRegistrationError, RECEIPT_SCHEMA, canonical_bytes,
        strict_loads, public_digest, validate_registration, validate_step_record, MAX_PUBLIC_BYTES)
    from private_fixture import _absolute_path, _open_directory

JOURNAL_SCHEMA = "tiny792-private-recorder-journal-event-v1"
EXPECTED_SCHEMA = "tiny792-private-approved-history-v1"


class PrivateVerificationError(ValueError):
    pass


def _fail(message):
    raise PrivateVerificationError(message)


def _safe_parent(path):
    try:
        path = _absolute_path(path)
        return path, _open_directory(path.parent, private=True)
    except Exception:
        _fail("recorder parent directory policy")


_SOURCE_FILES = ("private_registration.py", "private_verifier.py", "private_fixture.py", "private_contract.py", "registration.py", "trace_commitment.py", "private_pipe_verifier.py")


def source_fingerprints():
    """Public implementation identity, never any private artifact fingerprint."""
    directory = Path(__file__).resolve().parent
    return {name: hashlib.sha256((directory / name).read_bytes()).hexdigest() for name in _SOURCE_FILES}


def _check_source_pins(value):
    if type(value) is not dict or canonical_bytes(value) != canonical_bytes(source_fingerprints()):
        _fail("private recorder approved implementation identity")


def _training_configuration(executable, digest, input_fd):
    """Trusted startup configuration only; never accepted as an RPC payload."""
    supplied = (executable is not None, digest is not None, input_fd is not None)
    if not any(supplied):
        return None
    if not all(supplied):
        _fail("private recorder complete verifier startup configuration")
    try:
        try:
            from .private_pipe_verifier import checked_configuration
        except ImportError:
            from private_pipe_verifier import checked_configuration
        return checked_configuration(executable, digest, input_fd)
    except Exception:
        _fail("private recorder verifier startup configuration")


class PrivateRecorder:
    """Fresh append-only journal; replay is separate from live training authority."""
    def __init__(self, journal_path, *, training_verifier=None,
                 training_verifier_sha256=None, training_input_fd=None):
        configuration = _training_configuration(training_verifier, training_verifier_sha256,
                                                training_input_fd)
        self._training = None
        self.path, self._parent_fd = _safe_parent(journal_path)
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
        try:
            self._fd = os.open(self.path.name, flags, 0o600, dir_fd=self._parent_fd)
        except OSError:
            os.close(self._parent_fd)
            _fail("recorder journal requires a fresh safe path")
        info = os.fstat(self._fd)
        if info.st_nlink != 1 or info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) != 0o600:
            os.close(self._fd)
            os.close(self._parent_fd)
            _fail("recorder journal permissions or link count")
        os.fsync(self._fd)
        os.fsync(self._parent_fd)
        self.registration, self.records = None, []
        self._chain = "0" * 64
        self._key = secrets.token_bytes(32)
        self._issued = []
        if configuration is not None:
            try:
                try:
                    from .private_pipe_verifier import RecorderTrainingVerifier
                except ImportError:
                    from private_pipe_verifier import RecorderTrainingVerifier
                executable, digest, descriptor = configuration
                self._training = RecorderTrainingVerifier(self.path.parent, self._parent_fd,
                                                         executable, digest, descriptor)
            except Exception:
                self.close()
                _fail("private recorder verifier startup failed")

    def _append(self, kind, artifact, step):
        event = {"schema": JOURNAL_SCHEMA, "kind": kind, "step": step,
                 "previous_journal_digest": self._chain, "artifact": deepcopy(artifact)}
        encoded = canonical_bytes(event) + b"\n"
        if len(encoded) > MAX_PUBLIC_BYTES:
            _fail("recorder event public byte cap")
        try:
            view = memoryview(encoded)
            while view:
                count = os.write(self._fd, view)
                if not count:
                    _fail("recorder journal short write")
                view = view[count:]
            os.fsync(self._fd)
        except OSError:
            _fail("recorder journal durable write")
        self._chain = public_digest(event)
        reg = artifact if kind == "registration" else self.registration
        receipt = {"schema": RECEIPT_SCHEMA, "kind": kind, "run_id": reg["run_id"], "step": step,
                   "registration_digest": public_digest(reg), "artifact_digest": public_digest(artifact),
                   "journal_digest": self._chain, "proof_status": "not-generated",
                   "whole_training_verified": False, "end_to_end_zero_knowledge_claim": False}
        receipt["authenticator"] = hmac.new(self._key, canonical_bytes(receipt), hashlib.sha256).hexdigest()
        self._issued.append(deepcopy(receipt))
        return receipt

    def register(self, registration):
        if self.registration is not None or self.records:
            _fail("recorder duplicate registration")
        checked = validate_registration(registration)
        receipt = self._append("registration", checked, 0)
        self.registration = checked
        return receipt

    def append_step(self, record):
        if self.registration is None or len(self.records) >= 2:
            _fail("recorder step phase")
        checked = validate_step_record(self.registration, self.records, record)
        receipt = self._append("step", checked, len(self.records) + 1)
        self.records.append(checked)
        return receipt

    def check_receipt(self, receipt, *, kind, artifact, step):
        if not self._issued or canonical_bytes(receipt) != canonical_bytes(self._issued[-1]):
            _fail("receipt was not issued by this recorder")
        if (receipt["kind"] != kind or receipt["step"] != step
                or receipt["artifact_digest"] != public_digest(artifact)):
            _fail("recorder receipt artifact context")

    def proof_expected(self):
        if self.registration is None or len(self.records) != 2:
            _fail("deferred proofs require both independently recorded steps")
        return {"schema": EXPECTED_SCHEMA, "authority": {
                    "registration_digest": public_digest(self.registration),
                    "record_digests": [public_digest(record) for record in self.records]},
                "registration": deepcopy(self.registration), "records": deepcopy(self.records),
                "whole_training_verified": False, "end_to_end_zero_knowledge_claim": False}

    def start_training_verification(self):
        if self._training is None:
            _fail("private recorder training verifier not configured")
        # The public history and authority pins come from this recorder only.
        # No caller-supplied EXPECTED, verdict, executable or digest is accepted.
        return self._training.start(self.proof_expected())

    def finish_training_verification(self):
        if self._training is None:
            _fail("private recorder training verifier not configured")
        return self._training.finish()

    def close(self):
        if self._training is not None:
            self._training.close()
            self._training = None
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None
        if self._parent_fd is not None:
            os.close(self._parent_fd)
            self._parent_fd = None


def replay_journal(journal_path):
    """Validate durable public history, without minting live recorder receipts."""
    path, parent_fd = _safe_parent(journal_path)
    try:
        fd = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent_fd)
    except OSError:
        _fail("recorder replay safe path")
    finally:
        os.close(parent_fd)
    registration, records, chain = None, [], "0" * 64
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_uid != os.getuid()
                or stat.S_IMODE(info.st_mode) != 0o600 or info.st_size > 3 * MAX_PUBLIC_BYTES):
            _fail("recorder replay permissions or size")
        for index in range(4):
            line = stream.readline(MAX_PUBLIC_BYTES + 1)
            if not line:
                break
            if index >= 3 or not line.endswith(b"\n") or len(line) > MAX_PUBLIC_BYTES:
                _fail("recorder replay framing or census")
            event = strict_loads(line)
            if (type(event) is not dict or set(event) != {"schema", "kind", "step", "previous_journal_digest", "artifact"}
                    or event["schema"] != JOURNAL_SCHEMA or event["previous_journal_digest"] != chain
                    or type(event["step"]) is not int or event["step"] != index):
                _fail("recorder replay chain fields")
            if index == 0 and event["kind"] == "registration":
                registration = validate_registration(event["artifact"])
            elif index > 0 and event["kind"] == "step" and registration is not None:
                records.append(validate_step_record(registration, records, event["artifact"]))
            else:
                _fail("recorder replay event order")
            chain = public_digest(event)
    if registration is None:
        _fail("recorder replay empty journal")
    return {"registration": registration, "records": records, "journal_digest": chain,
            "whole_training_verified": False, "end_to_end_zero_knowledge_claim": False}


class PrivateRecorderClient:
    """Dedicated pipe is the receipt authority, never a caller-supplied success."""
    def __init__(self, journal_path, *, expected_source_sha256, python=None, environment=None,
                 training_verifier=None, training_verifier_sha256=None, training_input_fd=None):
        _check_source_pins(expected_source_sha256)
        configuration = _training_configuration(training_verifier, training_verifier_sha256,
                                                training_input_fd)
        arguments = [str(python or sys.executable), "-m", "marin_fp8_cpu.deepseek_cpu.private_verifier",
                     "--serve", "--journal", str(journal_path), "--source-pins-json",
                     canonical_bytes(expected_source_sha256).decode("utf8")]
        child_options = {}
        if configuration is not None:
            executable, digest, descriptor = configuration
            arguments.extend(["--training-verifier", str(executable),
                              "--training-verifier-sha256", digest,
                              "--training-input-fd", str(descriptor)])
            child_options["pass_fds"] = (descriptor,)
        self._process = subprocess.Popen(arguments, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                         stderr=None, env=environment, bufsize=0, **child_options)
        self._issued = []
        try:
            if self._request("status", None) != {"registered": False, "recorded_steps": 0, "whole_training_verified": False}:
                _fail("private recorder initial status")
        except Exception:
            self.close()
            raise

    def _request(self, operation, payload):
        if self._process.poll() is not None:
            _fail("private recorder process unavailable")
        view = memoryview(canonical_bytes({"operation": operation, "payload": payload}) + b"\n")
        while view:
            count = self._process.stdin.write(view)
            if not count:
                _fail("private recorder pipe write")
            view = view[count:]
        self._process.stdin.flush()
        line = self._process.stdout.readline(MAX_PUBLIC_BYTES + 1)
        if not line.endswith(b"\n") or len(line) > MAX_PUBLIC_BYTES:
            _fail("private recorder reply framing")
        reply = strict_loads(line)
        if type(reply) is not dict or set(reply) != {"ok", "result"} or reply["ok"] is not True:
            _fail("private recorder refused public metadata")
        return reply["result"]

    def register(self, registration):
        receipt = self._request("register", registration)
        self._issued.append(deepcopy(receipt))
        return receipt

    def append_step(self, record):
        receipt = self._request("append-step", record)
        self._issued.append(deepcopy(receipt))
        return receipt

    def check_receipt(self, receipt, *, kind, artifact, step):
        if not self._issued or canonical_bytes(receipt) != canonical_bytes(self._issued[-1]):
            _fail("private receipt did not arrive over recorder pipe")
        if (receipt.get("schema") != RECEIPT_SCHEMA or receipt.get("kind") != kind
                or type(receipt.get("step")) is not int or receipt["step"] != step
                or receipt.get("artifact_digest") != public_digest(artifact)
                or receipt.get("whole_training_verified") is not False
                or receipt.get("end_to_end_zero_knowledge_claim") is not False):
            _fail("private recorder receipt context")

    def proof_expected(self):
        return self._request("proof-expected", None)

    def start_training_verification(self):
        return self._request("start-training-verification", None)

    def finish_training_verification(self):
        return self._request("finish-training-verification", None)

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


def main():
    parser = argparse.ArgumentParser(description="Record only approved private-schema commitment metadata")
    parser.add_argument("--serve", action="store_true", required=True)
    parser.add_argument("--journal", required=True)
    parser.add_argument("--source-pins-json", required=True)
    parser.add_argument("--training-verifier")
    parser.add_argument("--training-verifier-sha256")
    parser.add_argument("--training-input-fd", type=int)
    args = parser.parse_args()
    recorder = None
    try:
        _check_source_pins(strict_loads(args.source_pins_json))
        recorder = PrivateRecorder(args.journal, training_verifier=args.training_verifier,
                                   training_verifier_sha256=args.training_verifier_sha256,
                                   training_input_fd=args.training_input_fd)
        while True:
            line = sys.stdin.buffer.readline(MAX_PUBLIC_BYTES + 1)
            if not line:
                break
            if not line.endswith(b"\n") or len(line) > MAX_PUBLIC_BYTES:
                _fail("private recorder request framing")
            value = strict_loads(line)
            if type(value) is not dict or set(value) != {"operation", "payload"}:
                _fail("private recorder request fields")
            op, payload = value["operation"], value["payload"]
            if op == "status" and payload is None:
                result = {"registered": recorder.registration is not None, "recorded_steps": len(recorder.records), "whole_training_verified": False}
            elif op == "register":
                result = recorder.register(payload)
            elif op == "append-step":
                result = recorder.append_step(payload)
            elif op == "proof-expected" and payload is None:
                result = recorder.proof_expected()
            elif op == "start-training-verification" and payload is None:
                result = recorder.start_training_verification()
            elif op == "finish-training-verification" and payload is None:
                result = recorder.finish_training_verification()
            else:
                _fail("private recorder unsupported operation")
            sys.stdout.buffer.write(canonical_bytes({"ok": True, "result": result}) + b"\n")
            sys.stdout.buffer.flush()
    except Exception:
        # Includes OS and JSON diagnostics: never echo paths, values, or input.
        print("private recorder refused request", file=sys.stderr)
        return 1
    finally:
        if recorder is not None:
            recorder.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
