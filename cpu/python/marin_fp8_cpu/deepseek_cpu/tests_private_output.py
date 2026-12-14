"""Synthetic local-storage checks; no real private inputs are used."""
import json
import os
from pathlib import Path
import tempfile
import unittest

from .private_output import PrivateOutput, PrivateOutputError


class OutputTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name).resolve()
        self.root.chmod(0o700)

    def tearDown(self):
        self.temp.cleanup()

    def test_private_file_and_redacted_repr(self):
        with PrivateOutput(self.root / "run") as store:
            store.write_json("capture.private.json", {"synthetic": [0, 1]})
            self.assertEqual(repr(store), "<PrivateOutput prover-only>")
            path = store.prover_path() / "capture.private.json"
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
            self.assertEqual(json.loads(path.read_bytes()), {"synthetic": [0, 1]})
        self.assertEqual((self.root / "run").stat().st_mode & 0o777, 0o700)

    def test_refuses_existing_directory(self):
        (self.root / "existing").mkdir(mode=0o700)
        with self.assertRaisesRegex(PrivateOutputError, "^private output rejected$"):
            PrivateOutput(self.root / "existing")

    def test_refuses_git_and_shared_parent(self):
        (self.root / ".git").write_text("synthetic")
        with self.assertRaises(PrivateOutputError):
            PrivateOutput(self.root / "run")
        (self.root / ".git").unlink()
        self.root.chmod(0o755)
        with self.assertRaises(PrivateOutputError):
            PrivateOutput(self.root / "run")

    def test_refuses_links_and_overwrites(self):
        source = self.root / "source"
        source.write_text("synthetic")
        with PrivateOutput(self.root / "run") as store:
            base = store.prover_path()
            (base / "link").symlink_to(source)
            os.link(source, base / "hardlink")
            for name in ("link", "hardlink"):
                with self.assertRaises(PrivateOutputError):
                    store.write_json(name, {})
            store.write_json("capture", {})
            with self.assertRaises(PrivateOutputError):
                store.write_json("capture", {"replacement": True})
            self.assertEqual(json.loads((base / "capture").read_text()), {})
        self.assertEqual(source.read_text(), "synthetic")

    def test_refuses_parent_symlink(self):
        (self.root / "real").mkdir(mode=0o700)
        (self.root / "alias").symlink_to(self.root / "real")
        with self.assertRaises(PrivateOutputError):
            PrivateOutput(self.root / "alias" / "run")

    def test_refuses_names_nonfinite_and_closed_writes(self):
        store = PrivateOutput(self.root / "run")
        for name, value in (("../escape", {}), ("x", float("nan")), ("x", {"bad": object()})):
            with self.assertRaisesRegex(PrivateOutputError, "^private output rejected$"):
                store.write_json(name, value)
        self.assertEqual(list(store.prover_path().iterdir()), [])
        store.close()
        store.close()
        with self.assertRaises(PrivateOutputError):
            store.write_json("x", {})

    def test_retained_directory_write(self):
        with PrivateOutput(self.root / "run") as store:
            (self.root / "run").rename(self.root / "retained")
            (self.root / "run").mkdir(mode=0o700)
            store.write_json("capture", {"synthetic": True})
            self.assertFalse((self.root / "run" / "capture").exists())
            self.assertTrue((self.root / "retained" / "capture").exists())
            with self.assertRaises(PrivateOutputError):
                store.prover_path()


if __name__ == "__main__":
    unittest.main()
