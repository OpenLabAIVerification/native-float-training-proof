"""Metadata/notary tests. Opaque mock roots here are NOT native proof evidence."""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import struct
import tempfile
import unittest

from . import dataset_s8 as dataset
from .dataset import PUBLIC_DATA_DIR, PUBLIC_FIXTURE_DIR
from .registration import (PRIVATE_NAMES, RegistrationError, build_registration, build_step_record,
                           canonical_bytes, digest, merkle_root, strict_loads, validate_state, object_root)
from .verifier import RegistryVerifier, RegistryProcessClient, VerificationError

DATA = Path(os.environ.get("DEEPSEEK_DATA_DIR", PUBLIC_DATA_DIR))
SOURCE = Path(os.environ["DEEPSEEK_SOURCE_SHARD"]) if os.environ.get("DEEPSEEK_SOURCE_SHARD") else None
PROFILE = Path(os.environ.get("DEEPSEEK_PROFILE", PUBLIC_FIXTURE_DIR / "PROFILE.json"))


def initial_state(data):
    def tensor(dtype, count, word):
        return {"dtype": dtype, "shape": [count], "words_hex": [word] * count}
    return {"masters": tensor("f32", 792, "3f123456"), "m": tensor("f32", 792, "00000000"),
            "v": tensor("f32", 792, "00000000"), "counters": tensor("i32", 3, "00000000"),
            "lr": tensor("f32", 1, struct.pack(">f", 0.0006).hex()),
            "rng": tensor("u32", 2, "12345678"), "loader": dataset.initial_cursor(data)}


def opaque_test_descriptors(state, version):
    # Exercises format, replay and privacy handling only. Positive genuine
    # allocation checks live in tests_native_registration.py, requiring Rust.
    return {name: {"scheme": "native-hiding-pcs-v1", "root": hashlib.sha256(f"unit-only-{version}-{name}".encode()).hexdigest(),
            "variables": 15, "hide": True, "queries": 896, "opening_cap": 5,
            "dtype": state[name]["dtype"], "shape": state[name]["shape"],
            "logical_words": len(state[name]["words_hex"])} for name in PRIVATE_NAMES}


def next_record(verifier, registration, retained, incoming_private):
    batch = verifier.expected_batch()
    after = deepcopy(retained)
    after["loader"] = deepcopy(batch["cursor_after"])
    after["counters"]["words_hex"] = [f"{int(word,16)+1:08x}" for word in retained["counters"]["words_hex"]]
    step = len(verifier.records) + 1
    private = opaque_test_descriptors(after, step)
    previous = digest(verifier.records[-1]) if verifier.records else digest(registration)
    record = build_step_record(registration, previous, step, retained, batch, after,
                               incoming_private=incoming_private, outgoing_private=private)
    return record, after, private


class RegistrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if SOURCE is None:
            raise unittest.SkipTest("set DEEPSEEK_SOURCE_SHARD to the actual pinned train.jsonl.zst; no source-membership substitution")
        cls.data = dataset.load_public_dataset(data_dir=DATA, source_shard=SOURCE)
        cls.recipe = json.loads(PROFILE.read_text())

    def setup_notary(self, journal_path=None):
        state = initial_state(self.data)
        private = opaque_test_descriptors(state, 0)
        reg = build_registration("ab" * 32, self.recipe, self.data.to_payload(), state, private_commitments=private)
        notary = RegistryVerifier(self.recipe, self.data, journal_path=journal_path)
        self.addCleanup(notary.close)
        return notary, reg, state, private

    def test_merkle_domain_order_length_and_strict_json(self):
        a = merkle_root("test-v1", [{"x": 1}, {"x": 2}])
        self.assertNotEqual(a, merkle_root("test-v2", [{"x": 1}, {"x": 2}]))
        self.assertNotEqual(a, merkle_root("test-v1", [{"x": 2}, {"x": 1}]))
        self.assertNotEqual(a, merkle_root("test-v1", [{"x": 1}, {"x": 2}, {"x": 2}]))
        for raw in (b'{"x":1,"x":2}', b'{"x":1.0}', b'{"x":NaN}'):
            with self.assertRaises((RegistrationError, ValueError)):
                strict_loads(raw)

    def test_raw_state_bounds_and_fp32_storage(self):
        state = initial_state(self.data)
        for name, word in [("m", "7f800000"), ("v", "7fc00001"), ("masters", "7f800000"), ("counters", "ffffffff"), ("rng", "ABCDEF00")]:
            bad = deepcopy(state)
            bad[name]["words_hex"][0] = word
            with self.assertRaises(RegistrationError):
                validate_state(bad)
        state["rng"]["shape"] = [True, 2]
        with self.assertRaises(RegistrationError):
            validate_state(state)

    def test_fp32_moments_keep_low_bits_and_reject_old_bf16_profile(self):
        state = initial_state(self.data)
        state["m"]["words_hex"][0] = "3dcccccd"
        state["v"]["words_hex"][0] = "3c23d70b"
        self.assertEqual(validate_state(state)["m"]["words_hex"][0], "3dcccccd")
        self.assertEqual(validate_state(state)["v"]["words_hex"][0], "3c23d70b")
        for name in ("m", "v"):
            bad = deepcopy(state)
            bad[name]["dtype"] = "bf16"
            with self.assertRaises(RegistrationError):
                validate_state(bad)
        old_recipe = deepcopy(self.recipe)
        old_recipe["profile_id"] = "deepseek-v3-inspired-ozaki-cpu-v1"
        with self.assertRaises(RegistrationError):
            build_registration("ab" * 32, old_recipe, self.data.to_payload(), state,
                               private_commitments=opaque_test_descriptors(state, 0))
        wrong_storage = deepcopy(self.recipe)
        wrong_storage["optimizer"]["moment_storage"] = "BF16"
        with self.assertRaises(RegistrationError):
            build_registration("ab" * 32, wrong_storage, self.data.to_payload(), state,
                               private_commitments=opaque_test_descriptors(state, 0))

    def test_public_initial_state_rules_and_exact_counter_transition(self):
        for field in ("counters", "lr", "loader"):
            state=initial_state(self.data)
            if field=="counters":state[field]["words_hex"][1]="00000001"
            elif field=="lr":state[field]["words_hex"]=[struct.pack(">f",.0007).hex()]
            else:state[field]=dataset.make_batch(self.data,state[field]).to_payload()["cursor_after"]
            private=opaque_test_descriptors(state,0)
            reg=build_registration("bc"*32,self.recipe,self.data.to_payload(),state,private_commitments=private)
            notary=RegistryVerifier(self.recipe,self.data);self.addCleanup(notary.close)
            with self.assertRaises(ValueError):notary.register(reg)
        changed_recipe=deepcopy(self.recipe);changed_recipe["optimizer"]["learning_rate"]=.001
        state=initial_state(self.data);state["lr"]["words_hex"]=[struct.pack(">f",.001).hex()]
        reg=build_registration("bc"*32,changed_recipe,self.data.to_payload(),state,private_commitments=opaque_test_descriptors(state,0))
        notary=RegistryVerifier(changed_recipe,self.data);self.addCleanup(notary.close)
        with self.assertRaises(VerificationError):notary.register(reg)
        notary,reg,before,private=self.setup_notary();notary.register(reg)
        record,_,_=next_record(notary,reg,before,private)
        record["outgoing_state"]["counters"]["words_hex"][0]="00000002"
        record["outgoing_roots"]["counters"]=object_root("counters",record["outgoing_state"]["counters"])
        with self.assertRaises(VerificationError):notary.append_step(record)

    def test_s8_batches_cover_all_ids_at_unmasked_input_positions(self):
        payload = self.data.to_payload()
        cursor = dataset.initial_cursor(self.data)
        offsets = payload["schedule"]["token_offsets"]
        covered = set()
        for index in range(2):
            batch = dataset.make_batch(self.data, cursor).to_payload()
            self.assertEqual(batch["schema"], "deepseek-public-batch-s8-v1")
            self.assertEqual(len(batch["tokens"]), 8)
            self.assertEqual(batch["loss_mask"], [1] * 7 + [0])
            self.assertEqual(batch["labels"], batch["tokens"][1:] + [0])
            self.assertEqual(batch["cursor_before"]["token_offset"], offsets[index])
            covered.update(token for token, mask in zip(batch["tokens"], batch["loss_mask"]) if mask)
            cursor = batch["cursor_after"]
        self.assertEqual(covered, set(range(8)))
        self.assertEqual(cursor["token_offset"], offsets[1] + 8)
        self.assertTrue(cursor["exhausted"])
        # This covers input IDs. It makes no claim that every parameter's
        # derivative is nonzero; the actual numerical run measures that.

    def test_mixed_s4_recipe_dataset_and_loader_policy_rejected(self):
        from . import dataset as original
        old = original.load_public_dataset(data_dir=DATA, source_shard=SOURCE)
        notary, reg, state, private = self.setup_notary()
        wrong = deepcopy(self.recipe)
        wrong["profile_id"] = "deepseek-v3-inspired-ozaki-cpu-fp32-moments-v1"
        with self.assertRaises(RegistrationError):
            build_registration("ab" * 32, wrong, self.data.to_payload(), state, private_commitments=private)
        wrong = deepcopy(self.recipe)
        wrong["architecture"]["sequence_length"] = 4
        with self.assertRaises(RegistrationError):
            build_registration("ab" * 32, wrong, self.data.to_payload(), state, private_commitments=private)
        with self.assertRaises(RegistrationError):
            build_registration("ab" * 32, self.recipe, old.to_payload(), state, private_commitments=private)
        bad = deepcopy(reg)
        bad["objects"]["loader"] = original.initial_cursor(old)
        bad["roots"]["loader"] = object_root("loader", bad["objects"]["loader"])
        with self.assertRaises(ValueError):
            notary.register(bad)

    def test_fixed_raw_dataset_root_does_not_authorize_changed_s8_schedule(self):
        notary, reg, _, _ = self.setup_notary()
        bad = deepcopy(reg)
        bad["objects"]["dataset"]["schedule"]["sequence_length"] = 4
        self.assertEqual(object_root("dataset", bad["objects"]["dataset"]), reg["roots"]["dataset"])
        with self.assertRaises(VerificationError):
            notary.register(bad)

    def test_coherent_s4_batch_payload_and_digest_refuse_under_s8(self):
        from . import dataset as original
        old = original.load_public_dataset(data_dir=DATA, source_shard=SOURCE)
        notary, reg, state, private = self.setup_notary()
        notary.register(reg)
        record, _, _ = next_record(notary, reg, state, private)
        wrong_batch = original.make_batch(old, original.initial_cursor(old)).to_payload()
        record["batch"] = wrong_batch
        record["batch_root"] = object_root("batch", wrong_batch)
        with self.assertRaises(ValueError):
            notary.append_step(record)

    def test_registration_receipt_and_private_payload_exclusion(self):
        notary, reg, state, private = self.setup_notary()
        receipt = notary.register(reg)
        notary.check_receipt(receipt, kind="registration-recorded", artifact_digest=digest(reg))
        self.assertEqual(reg["object_count"], 9)
        self.assertEqual(set(reg["objects"]), {"counters", "lr", "loader", "dataset", "recipe"})
        self.assertEqual(set(reg["private_commitments"]), set(PRIVATE_NAMES))
        for descriptor in reg["private_commitments"].values():
            self.assertNotIn("words_hex", descriptor)
        self.assertNotIn(b'"3f123456"', canonical_bytes(reg))
        self.assertNotIn(b'"12345678"', canonical_bytes(reg))
        self.assertEqual(receipt["proof_status"], "pending")
        with self.assertRaises(VerificationError):
            notary.finish_training(verified=True)

    def test_receipt_forgery_and_duplicate_registration(self):
        notary, reg, _, _ = self.setup_notary()
        receipt = notary.register(reg)
        receipt["artifact_digest"] = "00" * 32
        with self.assertRaises(VerificationError):
            notary.check_receipt(receipt, kind="registration-recorded", artifact_digest=digest(reg))
        with self.assertRaises(VerificationError):
            notary.register(reg)
        with self.assertRaises(VerificationError):
            notary.expected_batch()

    def test_public_recipe_dataset_and_private_payload_tamper_rejected(self):
        for mutation in ("recipe", "dataset", "private-leak", "hidden-flag", "moment-descriptor-dtype"):
            notary, reg, _, _ = self.setup_notary()
            bad = deepcopy(reg)
            if mutation == "recipe":
                bad["roots"]["recipe"] = "55" * 32
            elif mutation == "dataset":
                bad["objects"]["dataset"]["source_dataset"]["records"][0]["utf8_hex"] += "00"
            elif mutation == "private-leak":
                bad["objects"]["masters"] = {"words_hex": ["3f800000"]}
            elif mutation == "hidden-flag":
                bad["private_commitments"]["masters"]["hide"] = False
            else:
                bad["private_commitments"]["m"]["dtype"] = "bf16"
            with self.assertRaises((RegistrationError, VerificationError)):
                notary.register(bad)
            with self.assertRaises(VerificationError):
                notary.register(reg)

    def test_two_ordered_steps_reuse_only_lr_and_never_accept_full_claim(self):
        notary, reg, state, private = self.setup_notary()
        notary.register(reg)
        last_roots = reg["roots"]
        for step in (1, 2):
            record, state, private = next_record(notary, reg, state, private)
            receipt = notary.append_step(record)
            notary.check_receipt(receipt, kind="step-recorded", artifact_digest=digest(record), step=step)
            self.assertEqual(record["incoming_roots"], {key: last_roots[key] for key in record["incoming_roots"]})
            self.assertEqual(record["outgoing_roots"]["lr"], reg["roots"]["lr"])
            self.assertEqual(record["new_object_count"], 7)
            self.assertEqual(set(record["outgoing_state"]), {"counters", "lr", "loader"})
            self.assertNotIn(b'"3f123456"', canonical_bytes(record))
            last_roots = record["outgoing_roots"]
        self.assertEqual(len(notary._allocated), 23)
        with self.assertRaises(VerificationError):
            notary.expected_batch()
        with self.assertRaises(VerificationError):
            notary.finish_training({"verified": True})

    def test_record_context_batch_order_replay_and_failure_poison(self):
        for field in ("previous_digest", "registration_digest", "step", "incoming_roots", "batch", "outgoing_private", "proof_status"):
            notary, reg, state, private = self.setup_notary()
            notary.register(reg)
            record, _, _ = next_record(notary, reg, state, private)
            bad = deepcopy(record)
            if field in ("previous_digest", "registration_digest"):
                bad[field] = "66" * 32
            elif field == "step":
                bad[field] = 2
            elif field == "incoming_roots":
                bad[field]["masters"] = "66" * 32
            elif field == "batch":
                bad[field]["tokens"][0] ^= 1
            elif field == "outgoing_private":
                bad[field] = deepcopy(private)
            else:
                bad[field] = "verified"
            with self.assertRaises((RegistrationError, VerificationError, ValueError)):
                notary.append_step(bad)
            with self.assertRaises(VerificationError):
                notary.append_step(record)

    def test_bool_float_step_and_receipt_type_substitution_rejected(self):
        for step_value in (True, 1.0):
            notary, reg, state, private = self.setup_notary()
            notary.register(reg)
            record, _, _ = next_record(notary, reg, state, private)
            changed = deepcopy(record)
            changed["step"] = step_value
            with self.assertRaises((RegistrationError, VerificationError)):
                notary.append_step(changed)
        notary, reg, state, private = self.setup_notary()
        notary.register(reg)
        record, _, _ = next_record(notary, reg, state, private)
        receipt = notary.append_step(record)
        receipt["step"] = True
        with self.assertRaises(VerificationError):
            notary.check_receipt(receipt, kind="step-recorded", artifact_digest=digest(record), step=1)

    def test_notary_journal_replays_records_without_private_words(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "notary.bin"
            notary, reg, state, private = self.setup_notary(path)
            notary.register(reg)
            record, _, _ = next_record(notary, reg, state, private)
            notary.append_step(record)
            notary.close()
            self.assertNotIn(b'"3f123456"', path.read_bytes())
            self.assertNotIn(b'"12345678"', path.read_bytes())
            restarted = RegistryVerifier(self.recipe, self.data, journal_path=path)
            self.addCleanup(restarted.close)
            self.assertEqual(restarted.records, [record])
            self.assertEqual(restarted.expected_batch()["index"], 1)
            with self.assertRaises(VerificationError):
                restarted.finish_training()

    def test_component_has_actual_record_context_and_no_acceptance_shortcut(self):
        notary, reg, state, private = self.setup_notary()
        notary.register(reg)
        record, _, _ = next_record(notary, reg, state, private)
        notary.append_step(record)
        binding = notary.component_binding(1, "exact-e4m3fn-dot-rne32-v1", {"lhs": [0x3f800000], "rhs": [0x3f800000], "output": 0x3f800000})
        self.assertEqual(binding["registration_digest"], digest(reg))
        self.assertEqual(binding["record_digest"], digest(record))
        with self.assertRaises(VerificationError):
            notary.verify_component(binding, b'{"verified":true}')
        with self.assertRaises(VerificationError):
            notary.finish_training(binding, {"verified": True})

    def test_independent_notary_process_records_before_training_records(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "notary.bin"
            _, reg, state, private = self.setup_notary()
            with RegistryProcessClient(recipe_path=PROFILE, data_dir=DATA, source_shard=SOURCE, journal_path=path) as client:
                receipt = client.register(reg)
                client.check_receipt(receipt, kind="registration-recorded", artifact_digest=digest(reg))
                record, _, _ = next_record(client, reg, state, private)
                receipt = client.append_step(record)
                client.check_receipt(receipt, kind="step-recorded", artifact_digest=digest(record), step=1)
                self.assertEqual(client.state["loader"]["next_batch"], 1)
                self.assertNotIn("masters", client.state)
            self.assertNotIn(b'"3f123456"', path.read_bytes())

    def test_independently_approved_source_pins_reject_substitution(self):
        from .verifier import _source_fingerprints
        pins = _source_fingerprints()
        self.assertEqual(set(pins), {"registration.py", "verifier.py", "proof_journal.py", "dataset_s8.py", "dataset.py"})
        pins["verifier.py"] = "00" * 32
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(VerificationError):
                RegistryProcessClient(recipe_path=PROFILE, data_dir=DATA, source_shard=SOURCE,
                    journal_path=Path(directory) / "notary.bin", expected_source_hashes=pins)
            missing = _source_fingerprints()
            del missing["dataset_s8.py"]
            with self.assertRaises(VerificationError):
                RegistryProcessClient(recipe_path=PROFILE, data_dir=DATA, source_shard=SOURCE,
                    journal_path=Path(directory) / "notary.bin", expected_source_hashes=missing)


if __name__ == "__main__":
    unittest.main()
