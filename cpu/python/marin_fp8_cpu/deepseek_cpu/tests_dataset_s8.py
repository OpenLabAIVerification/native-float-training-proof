"""Public S8 schedule/membership tests; no model, build, or proof job."""
from copy import deepcopy
from dataclasses import replace
import hashlib
import os
from pathlib import Path
import unittest

from . import dataset as original
from . import dataset_s8 as s8


class SequenceEightDatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset = s8.load_public_dataset(source_membership=False)

    def test_same_frozen_source_record_root_and_new_schedule_commitment(self):
        base = original.load_public_dataset(source_membership=False)
        data = self.dataset
        self.assertEqual(data.excerpt_bytes, base.excerpt_bytes)
        self.assertEqual(len(data.excerpt_bytes), 1775)
        self.assertEqual(hashlib.sha256(data.excerpt_bytes).hexdigest(), original.EXCERPT_SHA256)
        self.assertEqual(data.tokens, base.tokens)
        self.assertEqual(len(data.tokens), 5325)
        self.assertEqual(data.dataset_root, "29598eca1e850b70740e6f51c37319fa2215ae96964d5d0f9a37d4afa5723752")
        self.assertEqual(data.dataset_root, base.dataset_root)
        self.assertEqual(data.to_payload()["source_dataset"], base.to_payload())
        self.assertEqual(data.to_payload()["profile_id"], s8.PROFILE_ID)
        self.assertEqual(data.to_payload()["source_dataset"]["profile_id"], original.PROFILE_ID)
        self.assertNotEqual(data.preprocessing_root, data.dataset_root)
        self.assertEqual(s8.verify_dataset(data, require_source_membership=False).to_payload(), data.to_payload())

    def test_earliest_nonoverlapping_window_uses_only_unmasked_input_ids(self):
        # Independent standard-library octal representation of the exact bytes.
        tokens = tuple(int(digit) for byte in self.dataset.excerpt_bytes for digit in format(byte, "03o"))
        self.assertEqual(self.dataset.window_offsets, (0, 23))
        self.assertEqual(s8.select_window_offsets(tokens), (0, 23))
        missing = {5, 6, 7}
        self.assertEqual(set(range(8)) - set(tokens[:7]), missing)
        for earlier in range(8, 23):
            self.assertFalse(missing.issubset(tokens[earlier:earlier + 7]))
        self.assertEqual(tokens[23:31], (0, 1, 5, 6, 1, 5, 7, 0))
        self.assertTrue(missing.issubset(tokens[23:30]))
        self.assertEqual(set(tokens[:7]) | set(tokens[23:30]), set(range(8)))
        # ID7 occurring only in a candidate's masked final position does not
        # qualify. A later final ID0 completes an eight-token eligible window.
        synthetic = tuple(range(7)) + (7,) + tuple(range(8))
        with self.assertRaises(s8.DatasetError):
            s8.select_window_offsets(synthetic)
        self.assertEqual(s8.select_window_offsets(synthetic + (0,)), (0, 9))
        for wrong in (tuple(range(8)), (0,) * 32, (False,) + synthetic[1:], synthetic + (8,)):
            with self.subTest(wrong=wrong[:8]), self.assertRaises(s8.DatasetError):
                s8.select_window_offsets(wrong)

    def test_two_batches_labels_mask_coverage_cursor_offsets_and_eof(self):
        cursor = s8.initial_cursor(self.dataset)
        first = s8.make_batch(self.dataset, cursor)
        second = s8.make_batch(self.dataset, first.cursor_after)
        self.assertEqual(first.tokens, (0, 4, 0, 1, 2, 3, 1, 4))
        self.assertEqual(first.labels, (4, 0, 1, 2, 3, 1, 4, 0))
        self.assertEqual(second.tokens, (0, 1, 5, 6, 1, 5, 7, 0))
        self.assertEqual(second.labels, (1, 5, 6, 1, 5, 7, 0, 0))
        self.assertEqual(first.loss_mask, (1, 1, 1, 1, 1, 1, 1, 0))
        self.assertEqual(second.loss_mask, first.loss_mask)
        self.assertEqual((cursor["token_offset"], first.cursor_after["token_offset"],
                          second.cursor_after["token_offset"]), (0, 23, 31))
        self.assertEqual(second.cursor_after["next_batch"], 2)
        self.assertTrue(second.cursor_after["exhausted"])
        self.assertEqual(second.cursor_after["epoch"], 0)
        covered = {token for batch in (first, second)
                   for token, mask in zip(batch.tokens, batch.loss_mask) if mask}
        self.assertEqual(covered, set(range(8)))
        self.assertEqual(s8.verify_batch(self.dataset, first.to_payload(), cursor), first)
        self.assertEqual(s8.verify_batch(self.dataset, second.to_payload(), first.cursor_after), second)
        s8.validate_loader_payload(self.dataset, second.cursor_after, expected_next_batch=2)
        with self.assertRaises(s8.DatasetError):
            s8.make_batch(self.dataset, second.cursor_after)

    def test_offsets_and_loader_fields_cannot_be_forged_or_replayed(self):
        for offsets in ((0, 24), (0, 8), (1, 23), (False, 23), [0, 23]):
            forged = replace(self.dataset, window_offsets=offsets)
            with self.subTest(offsets=offsets), self.assertRaises(s8.DatasetError):
                s8.verify_dataset(forged, require_source_membership=False)
        first = s8.make_batch(self.dataset, s8.initial_cursor(self.dataset))
        expected = first.cursor_after
        for name, value in (("token_offset", 8), ("token_offset", 24), ("epoch", 1),
                            ("exhausted", True), ("next_batch", True),
                            ("schema", "deepseek-loader-cursor-v1"),
                            ("schedule", original.SCHEDULE_ID), ("dataset_root", "0" * 64)):
            bad = dict(expected, **{name: value})
            with self.subTest(field=name, value=value), self.assertRaises(ValueError):
                s8.validate_loader_payload(self.dataset, bad, expected_next_batch=1)
        with self.assertRaises(s8.DatasetError):
            s8.validate_loader_payload(self.dataset, expected, expected_next_batch=0)
        with self.assertRaises(s8.DatasetError):
            s8.validate_loader_payload(self.dataset, first.cursor_before, expected_next_batch=1)

    def test_wrapper_rejects_mutation_even_with_the_same_raw_record_root(self):
        edits = (
            lambda p: p["schedule"].__setitem__("token_offsets", [0, 24]),
            lambda p: p["schedule"]["loss_mask"].__setitem__(7, 1),
            lambda p: p["schedule"].__setitem__("union_unmasked_input_ids", list(range(7))),
            lambda p: p.__setitem__("preprocessing_root", "0" * 64),
            lambda p: p.__setitem__("profile_id", original.PROFILE_ID),
            lambda p: p.__setitem__("dataset_root", "0" * 64),
            lambda p: p["source_dataset"]["records"][0]["record_metadata"].__setitem__("row_index", 2),
            lambda p: p["source_dataset"]["records"][0].__setitem__("utf8_hex", "00"),
            lambda p: p.__setitem__("source_membership", True),
            lambda p: p.__setitem__("extra", 1),
        )
        payload = self.dataset.to_payload()
        self.assertEqual(s8.validate_public_dataset(payload, self.dataset.excerpt_bytes,
                                                  source_membership=False).to_payload(), payload)
        for edit in edits:
            bad = deepcopy(payload)
            edit(bad)
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                s8.validate_public_dataset(bad, self.dataset.excerpt_bytes, source_membership=False)

    def test_batch_mask_last_token_labels_order_and_s4_mixing_are_refused(self):
        cursor = s8.initial_cursor(self.dataset)
        first = s8.make_batch(self.dataset, cursor)
        second = s8.make_batch(self.dataset, first.cursor_after)
        edits = (
            lambda p: p["loss_mask"].__setitem__(6, 0),
            lambda p: p["loss_mask"].__setitem__(7, 1),
            lambda p: p["loss_mask"].__setitem__(0, True),
            lambda p: p["labels"].__setitem__(7, 4),
            lambda p: p["tokens"].__setitem__(6, 7),
            lambda p: p["cursor_after"].__setitem__("token_offset", 8),
            lambda p: p.__setitem__("schema", "deepseek-public-batch-v1"),
        )
        for edit in edits:
            bad = first.to_payload()
            edit(bad)
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                s8.verify_batch(self.dataset, bad, cursor)
        with self.assertRaises(s8.DatasetError):
            s8.verify_batch(self.dataset, second.to_payload(), cursor)
        with self.assertRaises(s8.DatasetError):
            s8.verify_batch(self.dataset, first.to_payload(), first.cursor_after)
        base = self.dataset.source_dataset
        with self.assertRaises(s8.DatasetError):
            s8.verify_batch(self.dataset, original.make_batch(base, original.initial_cursor(base)), cursor)
        with self.assertRaises(s8.DatasetError):
            s8.validate_loader_payload(self.dataset, original.initial_cursor(base))

    def test_offline_boolean_and_forged_source_do_not_establish_membership(self):
        with self.assertRaises(s8.DatasetError):
            s8.verify_dataset(self.dataset)
        forged = replace(self.dataset, source_dataset=replace(self.dataset.source_dataset,
                                                             _source_bytes=b"wrong source"))
        self.assertTrue(forged.source_membership)
        with self.assertRaises(s8.DatasetError):
            s8.verify_dataset(forged)

    @unittest.skipUnless(os.environ.get("DEEPSEEK_WIKITEXT_SHARD"), "set DEEPSEEK_WIKITEXT_SHARD for full source membership")
    def test_complete_pinned_source_reverification_and_wrapper_round_trip(self):
        source = Path(os.environ["DEEPSEEK_WIKITEXT_SHARD"])
        data = s8.load_public_dataset(source_shard=source)
        self.assertTrue(data.source_membership)
        self.assertEqual(data.window_offsets, (0, 23))
        self.assertEqual(s8.verify_dataset(data).to_payload(), data.to_payload())
        self.assertEqual(s8.validate_public_dataset(data.to_payload(), data.excerpt_bytes,
                         source_shard=source).to_payload(), data.to_payload())
        damaged = bytearray(source.read_bytes())
        damaged[len(damaged) // 2] ^= 1
        with self.assertRaises(s8.DatasetError):
            s8.load_public_dataset(source_shard=bytes(damaged))


if __name__ == "__main__":
    unittest.main()
