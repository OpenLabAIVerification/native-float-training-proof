"""Metadata/lifecycle regressions only. No fake receipt is proof evidence."""
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from .registration import (RegistrationError, NativePCSClient, training_stream_policy,
                           training_stream_expected, TRAINING_STREAM_BYTES, TRAINING_STREAM_EVENTS, digest)
from .proof_journal import PublicProofJournal, JournalError, scan_frames, read_frames
from .verifier import (RegistryVerifier, PinnedTrainingStreamVerifier, VerificationError,
                       RegistryProcessClient, _training_receipt_loads, _required_training_components,
                       _require_declared_training_scope, DECLARED_TRAINING_SCOPE, DECLARED_TRAINING_RELATION)


def policy():
    return {"schema": "deepseek-required-training-stream-policy-v1", "factory": "deepseek-fixed119-s8-two-step-v1",
            "verifier_sha256": "1" * 64, "max_total_bytes": TRAINING_STREAM_BYTES, "max_events": TRAINING_STREAM_EVENTS}


class TrainingMetadataTests(unittest.TestCase):
    def test_policy_is_opt_in_strict_and_not_a_success_boolean(self):
        self.assertIsNone(training_stream_policy({}))
        p = {"trace_protocol": {}, "training_bundle": policy()}
        self.assertEqual(training_stream_policy(p), policy())
        for key, value in (("max_total_bytes", True), ("max_events", 64), ("factory", "caller-components"),
                           ("verifier_sha256", "bad"), ("full_acceptance", True)):
            q = {"trace_protocol": {}, "training_bundle": {**policy(), key: value}}
            with self.assertRaises(RegistrationError): training_stream_policy(q)

    def test_expected_binds_full_ordered_history_without_proof_claim(self):
        # Deliberately not a valid registry: exercises the canonical envelope
        # only; Rust factory/notary acceptance is never invoked or simulated.
        registration = {"objects": {"recipe": {"profile": {"trace_protocol": {}, "training_bundle": policy()}}},
                        "roots": {"recipe": "2" * 64, "dataset": "3" * 64}}
        records = [{"step": 1}, {"step": 2}]
        value = training_stream_expected(registration, records)
        self.assertEqual(value["authority"]["record_digests"], [digest(x) for x in records])
        self.assertNotEqual(value, training_stream_expected(registration, list(reversed(records))))
        self.assertNotIn("verified", value)
        self.assertEqual(len(_required_training_components()), 119)
        self.assertEqual(len(set(_required_training_components())), 119)

    def test_lost_owner_cannot_start_whole_stream(self):
        owner = NativePCSClient.__new__(NativePCSClient)
        owner._closed, owner._poisoned = True, False
        with self.assertRaises(RegistrationError): owner.prove_training_stream({}, output_directory="unused")
        self.assertTrue(owner._poisoned)

    def test_caller_truthy_adapter_and_incomplete_history_refuse(self):
        with self.assertRaises(VerificationError):
            RegistryVerifier({}, None, training_stream_verifier={"verified": True})
        notary = RegistryVerifier.__new__(RegistryVerifier)
        notary._training_policy, notary._poisoned, notary._registration, notary._records = {}, False, {}, [{}]
        with self.assertRaises(VerificationError): notary.training_stream_expected()

    def test_finish_rejects_flags_receipts_and_serialized_success_state(self):
        notary = RegistryVerifier.__new__(RegistryVerifier)
        notary._poisoned, notary._verified_training_stream = False, True
        notary._verified_relation_token = object()
        notary._verified_training_relation = {"declared_training_relation_verified": True, "whole_training_verified": True}
        for args, kwargs in (((), {}), ((notary._verified_training_relation,), {}), ((), {"verified": True})):
            with self.assertRaises(VerificationError): notary.finish_training(*args, **kwargs)
        # A stream-success boolean or a loaded public receipt cannot mint the
        # process-private capability created after Reader+audit+journal.
        self.assertIsNone(notary._current_declared_training_summary())

    def test_finish_client_routes_no_evidence_and_rejects_truthy_reply(self):
        from unittest.mock import Mock
        client = RegistryProcessClient.__new__(RegistryProcessClient)
        client._request = Mock(return_value={"declared_training_relation_verified": True})
        with self.assertRaises(VerificationError): client.finish_training(verified=True)
        client._request.assert_not_called()
        with self.assertRaises(VerificationError): client.finish_training()
        client._request.assert_called_once_with("finish-training", None)

    def test_partial_writer_scope_and_missing_reader_obligations_refuse(self):
        # Deliberately fabricated METADATA ONLY; no unmodified fixture is ever
        # submitted or asserted to constitute a genuine full-proof success.
        required = ("verified", "bridge_verified", "independent_verification", "actual_stream_bytes_verified",
                    "streamed_events_verified", "required_interfaces_closed", "declared_training_relation_verified",
                    "whole_training_verified", "full_step_verified", "whole_chain_verified")
        forbidden = ("all_trace_verified", "raw_code_and_i64_capture_bridge_verified", "seed_to_w0_verified",
                     "end_to_end_zero_knowledge_claim")
        fixture = {"schema": "deepseek-required-training-stream-receipt-v1", "scope": DECLARED_TRAINING_SCOPE,
                   "relation_id": DECLARED_TRAINING_RELATION, "required_components": _required_training_components(),
                   **{k: True for k in required}, **{k: False for k in forbidden}}
        for key in required:
            with self.subTest(missing=key), self.assertRaises(VerificationError):
                _require_declared_training_scope({**fixture, key: False})
        for key in forbidden:
            with self.subTest(overclaim=key), self.assertRaises(VerificationError):
                _require_declared_training_scope({**fixture, key: True})
        for scope in ("producer-required-two-step-training-stream", "bounded-original-native-kernel", "required-two-step-training-stream"):
            with self.subTest(scope=scope), self.assertRaises(VerificationError):
                _require_declared_training_scope({**fixture, "scope": scope})
        with self.assertRaises(VerificationError):
            _require_declared_training_scope({**fixture, "required_components": _required_training_components()[:-1]})

    def test_pin_and_bounded_strict_audit_parser_refuse(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "not-a-verifier"; p.write_bytes(b"fixture only")
            with self.assertRaises(VerificationError): PinnedTrainingStreamVerifier(p, "0" * 64)
        for raw in (b'{"verified":true,"verified":true}', b'{"n":1.0}', b'{"n":NaN}'):
            with self.assertRaises((VerificationError, ValueError)): _training_receipt_loads(raw)

    def test_public_census_bound_and_finite_parser_audit_caps(self):
        from . import verifier as module
        responses = 172234 + 8744 * 75
        self.assertLessEqual(responses, module.TRAINING_AUDIT_ITEMS)
        self.assertLessEqual(2 * responses, module.TRAINING_AUXILIARY_ITEMS)
        bound = (144 * module.TRAINING_AUDIT_ITEMS + 68 * module.TRAINING_AUXILIARY_ITEMS
                 + 68 * module.TRAINING_RESERVED_HEADERS + (8 << 20))
        self.assertLessEqual(bound, module.TRAINING_RECEIPT_BYTES)
        # Exercise rejection without constructing a multi-million-item fixture.
        with patch.object(module, "TRAINING_RECEIPT_BYTES", 4):
            with self.assertRaises(VerificationError): _training_receipt_loads(b'[0,0]')
        with patch.object(module, "TRAINING_AUXILIARY_ITEMS", 2):
            with self.assertRaises(VerificationError): _training_receipt_loads(b'[0,0,0]')

    def test_whole_failure_is_sticky_and_durably_aborted(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "journal"
            with PublicProofJournal(p, create=True) as journal:
                notary = RegistryVerifier.__new__(RegistryVerifier)
                notary._training_stream_verifier = None
                notary._proof_audit_started, notary._poisoned = True, False
                notary._registration, notary._journal = {}, journal
                with self.assertRaises(VerificationError): notary.verify_training_stream("unused")
                self.assertTrue(notary._poisoned)
                self.assertEqual([m["kind"] for m, *_ in scan_frames(p)], ["abort"])

    def test_actual_header_audit_is_required_and_merges_cross_proof_aliases(self):
        from .tests_trace_commitment import TraceAuditMetadataTests
        fixture = TraceAuditMetadataTests()
        audit, original, _ = fixture.auditor()
        first = fixture.receipt(original, 1)
        with self.assertRaises(VerificationError): audit._audit_trace_receipt(first, training=True)
        first["reserved_digests"] = [hashlib.sha256(b"first-actual-Program").hexdigest()]
        audit._audit_trace_receipt(first, training=True)
        second = fixture.receipt(original, 2)
        second["reserved_digests"] = [first["auxiliary_digests"][0]]
        before = dict(audit._proof_root_counts)
        with self.assertRaises(VerificationError): audit._audit_trace_receipt(second, training=True)
        self.assertEqual(audit._proof_root_counts, before)
        second["reserved_digests"] = [hashlib.sha256(b"second-actual-Program").hexdigest()]
        second["auxiliary_digests"][0] = first["reserved_digests"][0]
        with self.assertRaises(VerificationError): audit._audit_trace_receipt(second, training=True)

    def test_historical_graph_receipt_remains_partial_only(self):
        from .tests_trace_commitment import TraceAuditMetadataTests
        fixture = TraceAuditMetadataTests()
        audit, original, _ = fixture.auditor()
        value = fixture.receipt(original, 1)
        value["graph_sha256"] = value.pop("program_sha256")
        audit._audit_trace_receipt(value)
        self.assertFalse(audit._complete_proof_header_inventory)


class TrainingJournalTests(unittest.TestCase):
    def test_chunked_actual_bytes_and_truncation_without_read_all(self):
        with tempfile.TemporaryDirectory() as d:
            payload, journal_path = Path(d) / "stream", Path(d) / "journal"
            content = b"bounded fixture" * 100000
            payload.write_bytes(content)
            with PublicProofJournal(journal_path, create=True) as journal:
                journal.append_file("training-proof", {"expected_sha256": "1" * 64}, payload, max_bytes=TRAINING_STREAM_BYTES)
            frames = list(scan_frames(journal_path))
            self.assertEqual(len(frames), 1)
            metadata, offset, length, _ = frames[0]
            self.assertEqual(length, len(content))
            self.assertEqual(metadata["payload_sha256"], hashlib.sha256(content).hexdigest())
            with journal_path.open("rb") as stream:
                stream.seek(offset); self.assertEqual(stream.read(15), content[:15])
            with self.assertRaises(JournalError): list(read_frames(journal_path))
            raw = journal_path.read_bytes()
            journal_path.write_bytes(raw[:-1])
            with self.assertRaises(JournalError): list(scan_frames(journal_path))
            journal_path.write_bytes(raw)
            with journal_path.open("r+b") as stream:
                stream.seek(offset); stream.write(b"X")
            with self.assertRaises(JournalError): list(scan_frames(journal_path))

    def test_ordinary_caps_and_training_memory_path_stay_separate(self):
        with tempfile.TemporaryDirectory() as d:
            p, src = Path(d) / "journal", Path(d) / "source"; src.write_bytes(b"proof fixture")
            with PublicProofJournal(p, create=True) as journal:
                with self.assertRaises(JournalError): journal.append("training-proof", {}, b"x")
                with self.assertRaises(JournalError): journal.append_file("native-proof", {}, src, max_bytes=TRAINING_STREAM_BYTES)
                with self.assertRaises(JournalError): journal.append_file("training-proof", {}, src, max_bytes=TRAINING_STREAM_BYTES + 1)


if __name__ == "__main__": unittest.main()
