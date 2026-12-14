"""Public synthetic metadata only; no private fixture or genuine root is used."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from . import private_registration as p
from .private_verifier import PrivateRecorder
from .tests_private_registration import SyntheticOwner


class TrainingRegistrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir="/private/tmp")
        self.directory = Path(self.temp.name)
        self.layout = {"synthetic_public_layout": True}
        self.patches = [patch.object(p, "validate_layout", side_effect=lambda x: (deepcopy(x), p.TRACE_WORDS)),
                        patch.object(p, "layout_sha256", return_value=p.TRACE_LAYOUT_SHA256)]
        for item in self.patches:
            item.start()
        self.recorder = PrivateRecorder(self.directory / "synthetic.journal")

    def tearDown(self):
        self.recorder.close()
        for item in reversed(self.patches):
            item.stop()
        self.temp.cleanup()

    def register(self, policy=None):
        run = p.PrivateRun(SyntheticOwner(), "synthetic-v2", self.layout, self.recorder,
                           training_policy=policy)
        registration = run.register({r: [0] * p.ROLE_WORDS[r] for r in p.INITIAL_ROLES})
        return run, registration

    def test_v2_policy_registered_before_two_step_recording(self):
        run, registration = self.register(p.REQUIRED_TRAINING_POLICY)
        self.assertEqual(registration["protocol"]["schema"], p.TRAINING_PROTOCOL_SCHEMA)
        self.assertEqual(registration["protocol"]["training_policy"], p.REQUIRED_TRAINING_POLICY)
        for _ in range(2):
            run.commit_step([0] * 27, {r: [0] * p.ROLE_WORDS[r] for r in p.CHANGING_ROLES},
                            [0] * p.TRACE_WORDS)
        self.assertTrue(run.finish_recording()["proof_phase_ready"])
        self.assertIs(self.recorder.proof_expected()["whole_training_verified"], False)

    def test_default_v1_keeps_exact_component_protocol(self):
        _, registration = self.register()
        self.assertEqual(registration["protocol"]["schema"], p.PROTOCOL_SCHEMA)
        self.assertNotIn("training_policy", registration["protocol"])

    def test_policy_mismatch_and_extra_metadata_are_rejected(self):
        changes = {"max_nodes": 1 << 22, "max_total_bytes": 1 << 42,
                   "factory": "unapproved", "required_components": 125,
                   "end_to_end_zero_knowledge_claim": True, "extra": "unapproved"}
        for key, value in changes.items():
            with self.subTest(field=key):
                policy = deepcopy(p.REQUIRED_TRAINING_POLICY)
                policy[key] = value
                with self.assertRaises(p.PrivateRegistrationError):
                    p.protocol_metadata(self.layout, training_policy=policy)

    def test_recorded_registration_cannot_be_upgraded_without_changing_pins(self):
        run, registration = self.register()
        record = run.commit_step([0] * 27, {r: [0] * p.ROLE_WORDS[r] for r in p.CHANGING_ROLES},
                                 [0] * p.TRACE_WORDS)
        changed = deepcopy(registration)
        changed["protocol"] = p.protocol_metadata(self.layout, training_policy=p.REQUIRED_TRAINING_POLICY)
        p.validate_registration(changed)
        self.assertNotEqual(p.public_digest(changed), p.public_digest(registration))
        with self.assertRaises(p.PrivateRegistrationError):
            p.validate_step_record(changed, [], record)


if __name__ == "__main__":
    unittest.main()
