"""Small public-data tests; no training, graph compilation, or proof run."""

from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import unittest

from .dataset import (
    BATCH_COUNT, DatasetError, EXCERPT_SHA256, SOURCE_BYTES, SOURCE_SHA256,
    initial_cursor, load_public_dataset, make_batch, octal_decode, octal_encode,
    validate_loader_payload, validate_public_dataset, verify_batch, verify_dataset,
)


class PublicDatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset = load_public_dataset(source_membership=False)

    def test_all_byte_values_match_standard_octal_and_round_trip(self):
        values = bytes(range(256))
        expected = tuple(int(digit) for value in values for digit in format(value, "03o"))
        self.assertEqual(octal_encode(values), expected)
        self.assertEqual(octal_decode(expected), values)
        self.assertEqual(octal_decode(octal_encode("é\n戦".encode("utf-8"))), "é\n戦".encode("utf-8"))
        self.assertEqual(octal_encode(b""), ())
        self.assertEqual(octal_decode(()), b"")

    def test_noncanonical_or_partial_byte_encoding_is_refused(self):
        for value in ((0,), (0, 1), (4, 0, 0), (0, 0, 8), (0, 0, -1), (False, 0, 0), (0, 0, 1.0)):
            with self.subTest(value=value), self.assertRaises(DatasetError):
                octal_decode(value)

    def test_frozen_public_excerpt_and_exact_two_windows(self):
        dataset = self.dataset
        self.assertFalse(dataset.source_membership)
        self.assertEqual(len(dataset.excerpt_bytes), 1775)
        self.assertEqual(hashlib.sha256(dataset.excerpt_bytes).hexdigest(), EXCERPT_SHA256)
        self.assertEqual([record["record_metadata"]["row_index"] for record in dataset.manifest["records"]], [1, 2, 3])
        self.assertEqual(dataset.excerpt_bytes[:3], b" Se")
        self.assertEqual(len(dataset.tokens), 5325)
        self.assertEqual(octal_decode(dataset.tokens), dataset.excerpt_bytes)
        # These are decimal byte values32,83,101 encoded by standard octal.
        self.assertEqual(dataset.tokens[:9], (0, 4, 0, 1, 2, 3, 1, 4, 5))
        first = make_batch(dataset, initial_cursor(dataset))
        self.assertEqual(first.tokens, (0, 4, 0, 1))
        self.assertEqual(first.labels, (4, 0, 1, 0))
        self.assertEqual(first.loss_mask, (1, 1, 1, 0))
        self.assertEqual(verify_batch(dataset, first.to_payload(), initial_cursor(dataset)), first)
        second = make_batch(dataset, first.cursor_after)
        self.assertEqual(second.tokens, (2, 3, 1, 4))
        self.assertEqual(second.labels, (3, 1, 4, 0))
        self.assertEqual(second.cursor_after["next_batch"], BATCH_COUNT)
        self.assertTrue(second.cursor_after["exhausted"])
        self.assertEqual(second.cursor_after["token_offset"], 8)
        with self.assertRaises(DatasetError):
            make_batch(dataset, second.cursor_after)

    def test_source_membership_cannot_be_claimed_by_offline_data_or_boolean(self):
        with self.assertRaises(DatasetError):
            verify_dataset(self.dataset)
        forged = replace(self.dataset, _source_bytes=b"wrong source")
        self.assertTrue(forged.source_membership)
        with self.assertRaises(DatasetError):
            verify_dataset(forged)
        with self.assertRaises(DatasetError):
            validate_public_dataset(self.dataset.manifest, self.dataset.excerpt_bytes,
                                    source_membership=1)
        with self.assertRaises(DatasetError):
            validate_public_dataset(self.dataset.manifest, self.dataset.excerpt_bytes,
                                    source_shard=b"\0" * SOURCE_BYTES)

    def test_wrong_membership_metadata_and_coherent_excerpt_tamper_are_refused(self):
        edits = (
            lambda m: m["records"][0]["record_metadata"].__setitem__("row_index", 2),
            lambda m: m["records"][0]["record_metadata"].__setitem__("jsonl_byte_offset", 44),
            lambda m: m["source"].__setitem__("revision", "0" * 40),
            lambda m: m["source"].__setitem__("sha256", "0" * 64),
            lambda m: m.__setitem__("dataset_root", "0" * 64),
            lambda m: m["tokenizer"].__setitem__("vocab_size", 256),
            lambda m: m["schedule"].__setitem__("token_offsets", [4, 0]),
            lambda m: m["schedule"].__setitem__("shuffle", 0),
            lambda m: m.__setitem__("extra", True),
        )
        for edit in edits:
            manifest = self.dataset.manifest
            edit(manifest)
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                validate_public_dataset(manifest, self.dataset.excerpt_bytes, source_membership=False)
        manifest = self.dataset.manifest
        record = manifest["records"][0]
        altered = b"!" + bytes.fromhex(record["utf8_hex"])[1:]
        record["utf8_hex"] = altered.hex()
        record["record_metadata"]["text_sha256"] = hashlib.sha256(altered).hexdigest()
        excerpt = b"!" + self.dataset.excerpt_bytes[1:]
        manifest["excerpt"]["sha256"] = hashlib.sha256(excerpt).hexdigest()
        with self.assertRaises(DatasetError):
            validate_public_dataset(manifest, excerpt, source_membership=False)
        with self.assertRaises(DatasetError):
            validate_public_dataset(self.dataset.manifest, self.dataset.excerpt_bytes.lstrip(), source_membership=False)

    def test_cached_tokens_and_dataset_root_are_recomputed(self):
        for altered in (
            replace(self.dataset, tokens=(1,) + self.dataset.tokens[1:]),
            replace(self.dataset, tokens=(False,) + self.dataset.tokens[1:]),
            replace(self.dataset, tokens=(0.0,) + self.dataset.tokens[1:]),
            replace(self.dataset, dataset_root="0" * 64),
        ):
            with self.subTest(altered=altered.dataset_root), self.assertRaises(DatasetError):
                verify_dataset(altered, require_source_membership=False)

    def test_loader_cursor_rejects_skip_replay_and_inconsistent_fields(self):
        cursor = initial_cursor(self.dataset)
        edits = {
            "next_batch": True, "token_offset": 4, "epoch": 1,
            "exhausted": 0, "schedule": "different", "dataset_root": "0" * 64,
        }
        for name, value in edits.items():
            altered = dict(cursor, **{name: value})
            with self.subTest(field=name), self.assertRaises(ValueError):
                validate_loader_payload(self.dataset, altered, expected_next_batch=0)
        second_cursor = make_batch(self.dataset, cursor).cursor_after
        with self.assertRaises(DatasetError):
            validate_loader_payload(self.dataset, second_cursor, expected_next_batch=0)
        with self.assertRaises(DatasetError):
            validate_loader_payload(self.dataset, cursor, expected_next_batch=1)
        for index in (-1, 3):
            with self.assertRaises(DatasetError):
                validate_loader_payload(self.dataset, dict(cursor, next_batch=index))

    def test_batch_rejects_tokens_labels_mask_order_and_cursor_tamper(self):
        cursor = initial_cursor(self.dataset)
        first = make_batch(self.dataset, cursor)
        second = make_batch(self.dataset, first.cursor_after)
        edits = (
            lambda b: b["tokens"].__setitem__(0, 7),
            lambda b: b["labels"].__setitem__(3, 1),
            lambda b: b["loss_mask"].__setitem__(3, 1),
            lambda b: b["loss_mask"].__setitem__(0, True),
            lambda b: b["cursor_after"].__setitem__("token_offset", 8),
            lambda b: b.__setitem__("index", 1),
            lambda b: b.__setitem__("extra", 1),
        )
        for edit in edits:
            payload = first.to_payload()
            edit(payload)
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                verify_batch(self.dataset, payload, cursor)
        with self.assertRaises(DatasetError):
            verify_batch(self.dataset, second.to_payload(), cursor)
        with self.assertRaises(DatasetError):
            verify_batch(self.dataset, first.to_payload(), first.cursor_after)
        copy = first.cursor_after
        copy["token_offset"] = 999
        self.assertEqual(first.cursor_after["token_offset"], 4)

    @unittest.skipUnless(os.environ.get("DEEPSEEK_WIKITEXT_SHARD"), "set DEEPSEEK_WIKITEXT_SHARD for full public source verification")
    def test_complete_pinned_shard_independent_source_check(self):
        path = Path(os.environ["DEEPSEEK_WIKITEXT_SHARD"])
        dataset = load_public_dataset(source_shard=path)
        self.assertTrue(dataset.source_membership)
        self.assertEqual(verify_dataset(dataset).to_payload(), dataset.to_payload())
        source = path.read_bytes()
        self.assertEqual(hashlib.sha256(source).hexdigest(), SOURCE_SHA256)
        # Independent direct lookup of the frozen row ordinals in the public
        # shard, rather than relying on the producer's selected record payload.
        raw = subprocess.run([shutil.which("zstd"), "-dcq"], input=source,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True).stdout
        lines = raw.splitlines(keepends=True)
        self.assertTrue(json.loads(lines[0])["text"].strip().startswith("="))
        expected = b"\n".join(json.loads(lines[index])["text"].encode("utf-8") for index in (1, 2, 3))
        self.assertEqual(dataset.excerpt_bytes, expected)
        damaged = bytearray(source)
        damaged[len(damaged) // 2] ^= 1
        with self.assertRaises(DatasetError):
            load_public_dataset(source_shard=bytes(damaged))


if __name__ == "__main__":
    unittest.main()
