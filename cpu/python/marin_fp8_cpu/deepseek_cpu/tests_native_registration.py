"""Explicit genuine PCS integration; caller supplies the freshly built binary.

The callback is a synthetic transport/lifetime test, not native training or a
training proof. Actual native hiding commitments remain live throughout.
"""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest

from .registration import NativePCSClient, build_registration, canonical_bytes
from .verifier import RegistryProcessClient, VerificationError, execute_registered_training
from .tests_registration import DATA, SOURCE, PROFILE, initial_state
from . import dataset_s8 as dataset


class NativeRegistrationTests(unittest.TestCase):
    def test_genuine_private_commitments_receipt_before_callback_and_no_payload_leak(self):
        required = ("DEEPSEEK_SOURCE_SHARD", "DEEPSEEK_NATIVE_PCS_BINARY", "DEEPSEEK_NATIVE_PCS_SHA256")
        missing = [name for name in required if not os.environ.get(name)]
        if missing:
            self.skipTest("set explicit genuine integration inputs: " + ", ".join(missing))
        executable = Path(os.environ["DEEPSEEK_NATIVE_PCS_BINARY"])
        expected_sha = os.environ["DEEPSEEK_NATIVE_PCS_SHA256"]
        data = dataset.load_public_dataset(data_dir=DATA, source_shard=SOURCE)
        recipe = json.loads(PROFILE.read_text())
        initial = initial_state(data)
        with tempfile.TemporaryDirectory() as directory:
            journal = Path(directory) / "notary.bin"
            with NativePCSClient(executable, expected_sha) as owner:
                private = owner.commit_state(initial)
                reg = build_registration("cd" * 32, recipe, data.to_payload(), initial, private_commitments=private)
                with RegistryProcessClient(recipe_path=PROFILE, data_dir=DATA, source_shard=SOURCE, journal_path=journal) as verifier:
                    calls = []
                    def callback(state, batch):
                        # Registration/previous-step fsync+receipt precedes work.
                        self.assertIsNotNone(verifier.registration)
                        self.assertGreater(journal.stat().st_size, 8)
                        self.assertNotIn("masters", verifier.state)
                        self.assertEqual(state["masters"], initial["masters"])
                        calls.append(batch["index"])
                        after = deepcopy(state)
                        after["counters"]["words_hex"] = [f"{int(word,16)+1:08x}" for word in state["counters"]["words_hex"]]
                        after["loader"] = deepcopy(batch["cursor_after"])
                        # Nonzero low16 bits must survive the actual f32 native
                        # commitment route; this is a storage/lifecycle test.
                        after["m"]["words_hex"][0] = "3dcccccd"
                        after["v"]["words_hex"][0] = "3c23d70b"
                        return after, {"scope": "synthetic callback protocol test; no arithmetic acceptance"}
                    result = execute_registered_training(verifier, reg, callback, initial_state=initial, commitments=owner)
                    self.assertEqual(calls, [0, 1])
                    self.assertEqual(len(result["records"]), 2)
                    self.assertFalse(result["complete_training_verified"])
                    roots = [item["root"] for item in private.values()]
                    roots += [item["root"] for record in result["records"] for item in record["outgoing_private"].values()]
                    self.assertEqual(len(set(roots)), 12)
                    self.assertTrue(all(record["outgoing_private"][name]["dtype"] == "f32"
                                        for record in result["records"] for name in ("m", "v")))
                    self.assertNotIn(b'"3f123456"', journal.read_bytes())
                    self.assertNotIn(b'"12345678"', journal.read_bytes())
                    with self.assertRaises(VerificationError):
                        verifier.finish_training(verified=True)
                altered = deepcopy(initial)
                altered["masters"]["words_hex"][0] = "3f800000"
                with self.assertRaises(ValueError):
                    owner.authenticate_state(altered, private)


if __name__ == "__main__":
    unittest.main()
