import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest

from compare_nano_m1 import compare, PROFILE


class CompareNanoM1(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)
        self.required = {"weights.words": ("u32", (2,)), "optimizer.clip": ("u32", (2,))}

    def trace(self, subdir, rows):
        path = self.path / subdir
        path.mkdir(mode=0o700)
        records = []
        for name, words, frac in rows:
            record = {"name": name, "dtype": "u32", "shape": [len(words)]}
            if frac is not None:
                record["frac"] = frac
            file = path / f"{name}.bin"
            file.write_bytes(struct.pack(f"<{len(words)}I", *words))
            file.chmod(0o600)
            records.append(record)
        manifest = path / "manifest.json"
        manifest.write_text(json.dumps({"format": PROFILE, "step": 1, "records": records}))
        manifest.chmod(0o600)
        return path

    def test_equal_complete_and_missing_on_both_sides(self):
        first = ("weights.words", [6, 7], None)
        second = ("optimizer.clip", [0, 0], None)
        actual = self.trace("actual", [first, second])
        ref1 = self.trace("ref1", [first])
        ref2 = self.trace("ref2", [second])
        report = compare(actual, [ref1, ref2], required=self.required)
        self.assertEqual((report["status"], report["compared_words"]), ("equal", 4))
        report = compare(ref1, [ref1], required=self.required)
        self.assertEqual(report["status"], "incomplete")
        self.assertEqual(report["missing_actual"], ["optimizer.clip"])
        self.assertEqual(report["missing_reference"], ["optimizer.clip"])

    def test_counts_different_words_without_printing_values(self):
        actual = self.trace("actual", [("weights.words", [1, 0xAABBCCDD], None)])
        ref = self.trace("ref", [("weights.words", [1, 0x80000000], None)])
        report = compare(actual, [ref], required=self.required)
        self.assertEqual((report["status"], report["different_words"]), ("different", 1))

    def test_rejects_scale_mismatch_and_duplicate_records(self):
        actual = self.trace("actual", [("weights.words", [1, 2], 3)])
        ref = self.trace("ref", [("weights.words", [1, 2], 4)])
        with self.assertRaisesRegex(ValueError, "layouts or scales differ"):
            compare(actual, [ref], required=self.required)
        with self.assertRaisesRegex(ValueError, "duplicate reference boundary"):
            compare(actual, [ref, ref], required=self.required)

    def test_rejects_short_or_public_trace(self):
        actual = self.trace("actual", [("weights.words", [1, 2], None)])
        ref = self.trace("ref", [("weights.words", [1, 2], None)])
        path = ref / "weights.words.bin"
        path.write_bytes(b"\x00" * 4)
        with self.assertRaisesRegex(ValueError, "wrong file size"):
            compare(actual, [ref], required=self.required)
        path.chmod(0o644)
        with self.assertRaisesRegex(ValueError, "private regular file"):
            compare(actual, [ref], required=self.required)


if __name__ == "__main__":
    unittest.main()
