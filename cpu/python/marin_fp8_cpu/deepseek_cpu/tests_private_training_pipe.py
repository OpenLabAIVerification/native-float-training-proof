"""Public synthetic transport tests, NOT cryptographic training proofs.

The fake pinned executable tests child-channel authority/framing only. Actual
proof acceptance and deliberate-prefix rejection use the separate Rust Reader.
No private fixture, checkpoint, capture, dataset or real root is loaded.
"""
from copy import deepcopy
import hashlib
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from . import private_registration as p, private_verifier as v, private_pipe_verifier as pipe
from .tests_private_registration import SyntheticOwner


def synthetic_reader_source(mode):
    """The deliberate fake has no proof checker; it is only a pinned pipe peer."""
    return f'''#!{sys.executable}
import hashlib,json,sys,time
from pathlib import Path
raw=Path(sys.argv[1]).read_bytes()
body=sys.stdin.buffer.read()
mode={mode!r}
if mode == "reject": sys.exit(7)
if mode == "oversize":
    sys.stdout.buffer.write(b"x"*((1<<20)+1));sys.stdout.buffer.flush();sys.exit(0)
if mode == "hang": time.sleep(10);sys.exit(0)
value={{"schema":"tiny792-private126-required-training-reader-summary-v1",
"scope":"declared-private-two-step-training-relation",
"relation_id":"tiny792-private-s8-fp32-given-W0-two-step-custom-vjp-v2",
"expected_sha256":hashlib.sha256(raw).hexdigest(),"graph_sha256":"a"*64,
"plan_sha256":"b"*64,"proof_sha256":hashlib.sha256(body).hexdigest(),
"proof_bytes":len(body),"required_components":126,"required_interfaces_closed":True,
"events_verified":10,"arithmetic_packets_verified":4,"anchors_verified":9,
"opening_charge_items":5,"auxiliary_digest_items":6,"reserved_digest_items":2,
"audit_bounds":{{"native_response_upper_bound":100,"charged_root_upper_bound":100,
"auxiliary_digest_upper_bound":200,"reserved_digest_upper_bound":10,
"compact_receipt_byte_upper_bound":100000}},
"independent_verification":True,"actual_stream_bytes_verified":True,"physical_EOF_verified":True,
"declared_training_relation_verified":True,"whole_training_verified":True,"full_step_verified":True,
"whole_chain_verified":True,"all_trace_verified":False,"raw_code_and_i64_capture_bridge_verified":False,
"seed_to_w0_verified":False,"end_to_end_zero_knowledge_claim":False}}
if mode == "wrong-context": value["expected_sha256"]="0"*64
if mode == "bool-count": value["proof_bytes"]=True
if mode == "extra-field": value["producer_verdict"]=True
print(json.dumps(value,sort_keys=True,separators=(",",":")))
'''


class PrivateTrainingPipeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="public-synthetic-training-pipe-", dir="/private/tmp")
        self.directory = Path(self.temp.name)
        os.chmod(self.directory, 0o700)
        self.recorder = None
        self.fds = set()
        self.patches = [patch.object(p, "validate_layout", side_effect=lambda x: (deepcopy(x), p.TRACE_WORDS)),
                        patch.object(p, "layout_sha256", return_value=p.TRACE_LAYOUT_SHA256)]
        for item in self.patches:
            item.start()

    def tearDown(self):
        if self.recorder is not None:
            self.recorder.close()
        for fd in self.fds:
            try:
                os.close(fd)
            except OSError:
                pass
        for item in reversed(self.patches):
            item.stop()
        self.temp.cleanup()

    def executable(self, mode="accept"):
        executable = self.directory / f"PUBLIC-SYNTHETIC-FAKE-READER-{mode}"
        executable.write_text(synthetic_reader_source(mode))
        executable.chmod(0o700)
        return executable, hashlib.sha256(executable.read_bytes()).hexdigest()

    def channel(self):
        read_fd, write_fd = os.pipe()
        self.fds.update((read_fd, write_fd))
        return read_fd, write_fd

    def close_fd(self, fd):
        os.close(fd)
        self.fds.discard(fd)

    def recorded(self, mode="accept", *, policy=True):
        binary, digest = self.executable(mode)
        read_fd, write_fd = self.channel()
        self.recorder = v.PrivateRecorder(self.directory / "synthetic.journal",
            training_verifier=binary, training_verifier_sha256=digest, training_input_fd=read_fd)
        # Recorder owns this inherited-side descriptor after construction.
        self.fds.discard(read_fd)
        run = p.PrivateRun(SyntheticOwner(), "public-synthetic-channel", {"synthetic_layout": True},
            self.recorder, training_policy=p.REQUIRED_TRAINING_POLICY if policy else None)
        run.register({r: [0] * p.ROLE_WORDS[r] for r in p.INITIAL_ROLES})
        for _ in range(2):
            run.commit_step([0] * 27, {r: [0] * p.ROLE_WORDS[r] for r in p.CHANGING_ROLES},
                            [0] * p.TRACE_WORDS)
        run.finish_recording()
        return run, write_fd

    def test_only_own_pinned_child_can_supply_summary(self):
        _, write_fd = self.recorded()
        forged = self.recorder.proof_expected()
        forged["authority"]["registration_digest"] = "f" * 64
        expected = pipe.training_expected(self.recorder.proof_expected())
        started = self.recorder.start_training_verification()
        self.assertIs(started["whole_training_verified"], False)
        self.assertEqual(started["expected_sha256"], hashlib.sha256(p.canonical_bytes(expected)).hexdigest())
        self.assertEqual(p.strict_loads((self.directory / "training.expected.public.json").read_bytes()), expected)
        self.assertEqual((self.directory / "training.expected.public.json").stat().st_mode & 0o777, 0o600)
        os.write(write_fd, b"PUBLIC-SYNTHETIC-NOT-A-PROOF")
        self.close_fd(write_fd)
        result = self.recorder.finish_training_verification()
        self.assertEqual(result["expected_sha256"], started["expected_sha256"])
        self.assertIs(result["independent_verification"], True)
        self.assertIs(result["end_to_end_zero_knowledge_claim"], False)
        with self.assertRaises(pipe.PrivatePipeError):
            self.recorder.finish_training_verification()
        with self.assertRaises(pipe.PrivatePipeError):
            self.recorder.start_training_verification()

    def test_nonzero_child_exit_is_a_nonaccepting_result(self):
        _, write_fd = self.recorded("reject")
        self.recorder.start_training_verification()
        self.close_fd(write_fd)
        result = self.recorder.finish_training_verification()
        self.assertEqual(result["schema"], "tiny792-private-verifier-rejected-v1")
        self.assertEqual(result["status"], "rejected")
        self.assertIs(result["verified"], False)
        self.assertIs(result["whole_training_verified"], False)

    def test_strict_child_context_types_extra_fields_and_byte_cap(self):
        for mode in ("wrong-context", "bool-count", "extra-field", "oversize"):
            with self.subTest(mode=mode):
                # Separate fresh journal/expected filenames for each channel.
                original = self.directory
                self.directory = original / mode
                self.directory.mkdir(mode=0o700)
                _, write_fd = self.recorded(mode)
                self.recorder.start_training_verification()
                os.write(write_fd, b"PUBLIC-SYNTHETIC-NOT-A-PROOF")
                self.close_fd(write_fd)
                with self.assertRaises(pipe.PrivatePipeError):
                    self.recorder.finish_training_verification()
                self.recorder.close()
                self.recorder = None
                self.directory = original

    def test_early_start_default_channel_and_v1_history_cannot_accept(self):
        self.recorder = v.PrivateRecorder(self.directory / "default.journal")
        with self.assertRaises(v.PrivateVerificationError):
            self.recorder.start_training_verification()
        self.recorder.close()
        self.recorder = None
        _, write_fd = self.recorded(policy=False)
        with self.assertRaises(pipe.PrivatePipeError):
            self.recorder.start_training_verification()
        self.close_fd(write_fd)

    def test_early_history_and_forged_pins_are_rejected(self):
        binary, digest = self.executable()
        read_fd, _ = self.channel()
        self.recorder = v.PrivateRecorder(self.directory / "synthetic.journal",
            training_verifier=binary, training_verifier_sha256=digest, training_input_fd=read_fd)
        self.fds.discard(read_fd)
        with self.assertRaises(v.PrivateVerificationError):
            self.recorder.start_training_verification()
        self.recorder.close()
        self.recorder = None
        # A standalone helper cannot silently accept mismatched authority pins.
        nested = self.directory / "complete"
        nested.mkdir(mode=0o700)
        self.directory = nested
        _, _ = self.recorded()
        history = self.recorder.proof_expected()
        history["authority"]["record_digests"][0] = "0" * 64
        with self.assertRaises(pipe.PrivatePipeError):
            pipe.training_expected(history)

    def test_launch_configuration_refuses_write_end_wrong_pin_and_partial(self):
        binary, digest = self.executable()
        read_fd, write_fd = self.channel()
        for args in ((binary, digest, write_fd), (binary, "0" * 64, read_fd),
                     (binary, digest, True), (binary, None, read_fd)):
            with self.subTest(args=args), patch.object(v.subprocess, "Popen") as child:
                with self.assertRaises(v.PrivateVerificationError):
                    v.PrivateRecorderClient(self.directory / "unused.journal",
                        expected_source_sha256=v.source_fingerprints(),
                        training_verifier=args[0], training_verifier_sha256=args[1],
                        training_input_fd=args[2])
                child.assert_not_called()
        self.assertIn("private_pipe_verifier.py", v.source_fingerprints())

    def test_finish_timeout_and_existing_expected_file_cannot_accept(self):
        _, write_fd = self.recorded("hang")
        self.recorder.start_training_verification()
        self.close_fd(write_fd)
        with patch.object(pipe, "FINISH_TIMEOUT_SECONDS", 0.1):
            with self.assertRaises(pipe.PrivatePipeError):
                self.recorder.finish_training_verification()
        self.recorder.close()
        self.recorder = None
        nested = self.directory / "existing"
        nested.mkdir(mode=0o700)
        self.directory = nested
        _, _ = self.recorded()
        (nested / "training.expected.public.json").write_text("PUBLIC-SYNTHETIC-EXISTING")
        with self.assertRaises(pipe.PrivatePipeError):
            self.recorder.start_training_verification()

    def test_client_startup_passes_only_read_fd_and_rejects_verdict_payloads(self):
        binary, digest = self.executable()
        read_fd, write_fd = self.channel()
        # This starts only the public recorder; no training or fake verifier is run.
        client = v.PrivateRecorderClient(self.directory / "rpc.journal",
            expected_source_sha256=v.source_fingerprints(), training_verifier=binary,
            training_verifier_sha256=digest, training_input_fd=read_fd)
        self.close_fd(read_fd)
        self.close_fd(write_fd)
        try:
            with self.assertRaises(v.PrivateVerificationError):
                client._request("finish-training-verification", {"whole_training_verified": True})
        finally:
            client.close()


if __name__ == "__main__":
    unittest.main()
