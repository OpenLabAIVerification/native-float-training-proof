"""Synthetic metadata/lifecycle tests. No private fixture or proof is loaded."""
from copy import deepcopy
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

try:
    from . import private_registration as p
    from .private_verifier import PrivateRecorder, PrivateVerificationError, PrivateRecorderClient, replay_journal
except ImportError:
    import private_registration as p
    from private_verifier import PrivateRecorder, PrivateVerificationError, PrivateRecorderClient, replay_journal


class SyntheticOwner:
    """Schema test double; roots are explicitly not cryptographic commitments."""
    def __init__(self):
        self.count = 0
        self.frozen = False
        self.seen = []
    def commit_object(self, role, words, context):
        if self.frozen:
            raise p.PrivateRegistrationError("synthetic owner frozen")
        p.checked_words(role, words)
        pages = []
        for i in range((len(words) + p.PAGE_DATA_WORDS - 1) // p.PAGE_DATA_WORDS):
            self.count += 1
            native = {"scheme": "native-hiding-pcs-v1", "root": f"{self.count:064x}", "variables": 15,
                      "hide": True, "queries": 896, "opening_cap": 5, "dtype": "u32", "shape": [16384], "logical_words": 16384}
            pages.append({"index": i, "native": native})
            self.seen.append(p.page_prefix(context, role, i))
        return p.object_descriptor(role, context, pages)
    def freeze(self, registration, records, receipts):
        if len(records) != 2 or len(receipts) != 3:
            raise p.PrivateRegistrationError("synthetic deferred gate")
        self.frozen = True
        return {"recorded_steps": 2, "proof_phase_ready": True, "whole_training_verified": False}


class PrivateRegistrationTests(unittest.TestCase):
    def setUp(self):
        # The schema/lifecycle suite substitutes public synthetic layout metadata;
        # actual pinned layout and native roots are separate integration tests.
        self.layout = {"public_synthetic_layout": True}
        self.layout_patch = patch.object(p, "validate_layout", side_effect=lambda x: (deepcopy(x), p.TRACE_WORDS))
        self.hash_patch = patch.object(p, "layout_sha256", return_value=p.TRACE_LAYOUT_SHA256)
        self.layout_patch.start()
        self.hash_patch.start()
        self.directory = tempfile.TemporaryDirectory(prefix="private-registration-test-", dir="/private/tmp")
        self.path = Path(self.directory.name)
        os.chmod(self.path, 0o700)
        self.recorder = PrivateRecorder(self.path / "journal.jsonl")
        self.owner = SyntheticOwner()
        self.run = p.PrivateRun(self.owner, "synthetic-private-test", self.layout, self.recorder)
        self.words = {r: [0] * p.ROLE_WORDS[r] for r in p.INITIAL_ROLES}
    def tearDown(self):
        self.recorder.close()
        self.directory.cleanup()
        self.layout_patch.stop()
        self.hash_patch.stop()
    def register(self):
        return self.run.register(deepcopy(self.words))
    def step(self):
        return self.run.commit_step([0] * 27, {r: [0] * p.ROLE_WORDS[r] for r in p.CHANGING_ROLES}, [0] * p.TRACE_WORDS)
    def complete(self):
        reg = self.register()
        records = [self.step(), self.step()]
        return reg, records
    def test_logical_and_physical_census(self):
        reg, records = self.complete()
        self.assertEqual(len(reg["objects"]) + 1, 10)
        self.assertEqual(len(records), 2)
        self.assertEqual(self.owner.count, 43)
        self.assertEqual(sum(len(d["pages"]) for d in reg["objects"].values()), 9)
        self.assertEqual(sum(len(d["pages"]) for d in [*records[0]["outgoing_objects"].values(), records[0]["batch"], records[0]["trace"]]), 17)
    def test_private_arrays_absent_from_public_schema(self):
        self.words["recipe"][0] = 0x12345678
        self.words["masters"][0] = 0x3e800000
        reg, records = self.complete()
        encoded = p.canonical_bytes([reg, records])
        for forbidden in (b'"words"', b'"words_hex"', b'"tokens"', b'"labels"', b'"loss_mask"', b'"source_sha256"', b'"training_seed_u32"', b'"record_count"', b'"utf8_length"'):
            self.assertNotIn(forbidden, encoded)
        self.assertNotIn(b"305419896", encoded)
        for descriptor in reg["objects"].values():
            self.assertTrue(descriptor["pages"][0]["native"]["hide"])
    def test_same_incoming_root_set_reused_between_steps(self):
        reg, records = self.complete()
        self.assertEqual(records[0]["incoming_roots"], p.root_map(reg["objects"]))
        self.assertEqual(records[1]["incoming_roots"], records[0]["outgoing_roots"])
        self.assertEqual(records[1]["outgoing_roots"]["lr"], reg["roots"]["lr"])
    def test_early_proof_gate_and_step_gate(self):
        with self.assertRaises(p.PrivateRegistrationError):
            self.run.before_step(1)
        with self.assertRaises(p.PrivateRegistrationError):
            self.run.finish_recording()
        self.register()
        with self.assertRaises(PrivateVerificationError):
            self.recorder.proof_expected()
        self.step()
        with self.assertRaises(p.PrivateRegistrationError):
            self.run.finish_recording()
        self.step()
        self.assertTrue(self.run.finish_recording()["proof_phase_ready"])
        self.assertFalse(self.recorder.proof_expected()["whole_training_verified"])
    def test_failed_notary_ack_blocks_next_step(self):
        self.register()
        with patch.object(self.recorder, "append_step", side_effect=PrivateVerificationError("synthetic refusal")):
            with self.assertRaises(PrivateVerificationError):
                self.step()
        with self.assertRaises(p.PrivateRegistrationError):
            self.run.before_step(2)
    def test_receipt_cannot_be_fabricated(self):
        reg = self.register()
        receipt = deepcopy(self.run.receipts[0])
        receipt["authenticator"] = "f" * 64
        with self.assertRaises(PrivateVerificationError):
            self.recorder.check_receipt(receipt, kind="registration", artifact=reg, step=0)
    def test_prefix_changes_with_role_run_step_and_history(self):
        reg, records = self.complete()
        a = p.page_prefix(reg["objects"]["m"]["context"], "m", 0)
        b = p.page_prefix(reg["objects"]["v"]["context"], "v", 0)
        c = p.page_prefix(records[0]["outgoing_objects"]["m"]["context"], "m", 0)
        self.assertEqual(len(a), 24)
        self.assertNotEqual(a, b)
        self.assertNotEqual(a, c)
        different = p.object_context("other-synthetic-run", "m")
        self.assertNotEqual(a, p.page_prefix(different, "m", 0))
    def test_rejects_legacy_or_extra_public_payload_fields(self):
        reg = self.register()
        for changed in ({**reg, "schema": "deepseek-registration-v1"}, {**reg, "tokens": [0] * 8}):
            with self.assertRaises(p.PrivateRegistrationError):
                p.validate_registration(changed)
        changed = deepcopy(reg)
        changed["objects"]["dataset"]["private_length"] = 4
        with self.assertRaises(p.PrivateRegistrationError):
            p.validate_registration(changed)
    def test_rejects_changed_role_context_root_and_padding_geometry(self):
        reg = self.register()
        for field, bad in (("hide", False), ("logical_words", 8203), ("shape", [8203]), ("queries", 1), ("variables", 14)):
            changed = deepcopy(reg)
            changed["objects"]["dataset"]["pages"][0]["native"][field] = bad
            with self.assertRaises(p.PrivateRegistrationError):
                p.validate_registration(changed)
        changed = deepcopy(reg)
        changed["objects"]["masters"] = deepcopy(changed["objects"]["m"])
        with self.assertRaises(p.PrivateRegistrationError):
            p.validate_registration(changed)
    def test_rejects_reordered_skipped_and_forked_step(self):
        reg, records = self.complete()
        for changed in ({**records[0], "step": 2}, {**records[0], "previous_digest": "f" * 64}, {**records[0], "incoming_roots": records[1]["outgoing_roots"]}):
            with self.assertRaises(p.PrivateRegistrationError):
                p.validate_step_record(reg, [], changed)
    def test_rejects_fresh_root_alias(self):
        reg = self.register()
        changed = deepcopy(reg)
        changed["objects"]["m"]["pages"][0]["native"]["root"] = changed["objects"]["v"]["pages"][0]["native"]["root"]
        body = {k: v for k, v in changed["objects"]["m"].items() if k != "aggregate_sha256"}
        changed["objects"]["m"]["aggregate_sha256"] = p.public_digest(body)
        changed["roots"]["m"] = changed["objects"]["m"]["aggregate_sha256"]
        with self.assertRaises(p.PrivateRegistrationError):
            p.validate_registration(changed)
    def test_durable_journal_replays_both_records(self):
        reg, records = self.complete()
        result = replay_journal(self.path / "journal.jsonl")
        self.assertEqual(result["registration"], reg)
        self.assertEqual(result["records"], records)
        self.assertFalse(result["whole_training_verified"])
    def test_journal_tampering_and_truncation_rejected(self):
        self.complete()
        self.recorder.close()
        path = self.path / "journal.jsonl"
        raw = path.read_bytes()
        path.write_bytes(raw[:-1])
        with self.assertRaises(PrivateVerificationError):
            replay_journal(path)
    def test_journal_rejects_overwrite_links_and_unsafe_modes(self):
        with self.assertRaises(PrivateVerificationError):
            PrivateRecorder(self.path / "journal.jsonl")
        (self.path / "link").symlink_to(self.path / "journal.jsonl")
        with self.assertRaises(PrivateVerificationError):
            replay_journal(self.path / "link")
        os.link(self.path / "journal.jsonl", self.path / "hardlink")
        with self.assertRaises(PrivateVerificationError):
            replay_journal(self.path / "hardlink")
        (self.path / "hardlink").unlink()
        os.chmod(self.path, 0o755)
        with self.assertRaises(PrivateVerificationError):
            replay_journal(self.path / "journal.jsonl")
        os.chmod(self.path, 0o700)
    def test_journal_rejects_fifo_without_blocking(self):
        os.mkfifo(self.path / "fifo", 0o600)
        with self.assertRaises(PrivateVerificationError):
            replay_journal(self.path / "fifo")
    def test_tensor_exact_raw_domains(self):
        self.assertEqual(p.tensor_words({"dtype": "u32", "shape": [2], "words_hex": ["00000000", "ffffffff"]}, "rng"), [0, 0xffffffff])
        for bad in ([-1], [True], [1 << 32]):
            with self.assertRaises(p.PrivateRegistrationError):
                p.checked_words("lr", bad)
        with self.assertRaises(p.PrivateRegistrationError):
            p.tensor_words({"dtype": "f32", "shape": [1], "words_hex": ["7f800000"]}, "lr")
    def test_unapproved_trace_layout_rejected_without_test_substitution(self):
        self.layout_patch.stop()
        self.hash_patch.stop()
        try:
            with self.assertRaises(Exception):
                p.protocol_metadata(self.layout)
        finally:
            self.layout_patch.start()
            self.hash_patch.start()
    def test_native_owner_rejects_seeded_environment_before_execution(self):
        with patch.object(p.subprocess, "Popen") as process:
            with self.assertRaises(p.PrivateRegistrationError):
                p.NativePrivateOwner("/not-an-executable", "0" * 64, environment={"ZKML_HIDE_SEEDS": "forbidden"})
            process.assert_not_called()
    def test_native_owner_rejects_wrong_hash_symlink_fifo_and_writable_binary(self):
        executable = self.path / "synthetic-public-executable"
        executable.write_bytes(b"#!/bin/sh\nexit 0\n")
        os.chmod(executable, 0o700)
        link = self.path / "executable-link"
        link.symlink_to(executable)
        fifo = self.path / "executable-fifo"
        os.mkfifo(fifo, 0o700)
        with patch.object(p.subprocess, "Popen") as process:
            for candidate in (executable, link, fifo, Path("relative-executable")):
                with self.assertRaises(p.PrivateRegistrationError):
                    p.NativePrivateOwner(candidate, "0" * 64)
            os.chmod(executable, 0o722)
            with self.assertRaises(p.PrivateRegistrationError):
                p.NativePrivateOwner(executable, "0" * 64)
            process.assert_not_called()
    def test_recorder_rejects_unapproved_source_identity_before_execution(self):
        import sys
        module = sys.modules[PrivateRecorderClient.__module__]
        with patch.object(module, "source_fingerprints", return_value={"public-source": "0" * 64}):
            with patch.object(module.subprocess, "Popen") as process:
                with self.assertRaises(PrivateVerificationError):
                    PrivateRecorderClient(self.path / "unused-journal", expected_source_sha256={"public-source": "1" * 64})
                process.assert_not_called()

    def test_recorder_real_child_starts_with_package_context_and_closes(self):
        import sys
        module = sys.modules[PrivateRecorderClient.__module__]
        journal = self.path / "actual-child-empty-journal"
        client = PrivateRecorderClient(journal, expected_source_sha256=module.source_fingerprints())
        try:
            self.assertEqual(client._request("status", None),
                             {"registered": False, "recorded_steps": 0, "whole_training_verified": False})
        finally:
            client.close()
        self.assertEqual(journal.stat().st_mode & 0o777, 0o600)
        self.assertEqual(journal.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
