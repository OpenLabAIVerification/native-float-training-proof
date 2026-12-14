"""Synthetic nonsecret fixtures only; no training or proof runs."""
from copy import deepcopy
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import stat
import subprocess
import shutil
import tempfile
import unittest
from unittest.mock import patch

from . import private_fixture as fixture
from .private_contract import public_preparation_status


class PrivateFixtureTests(unittest.TestCase):
    def setUp(self):
        self.directory=tempfile.TemporaryDirectory(prefix="tiny792-private-input-test-",dir="/private/tmp")
        self.addCleanup(self.directory.cleanup)
        self.root=Path(self.directory.name)
        self.source=self.root/"source.jsonl"
        text=" cab dog? zebra jump 01234567 ABCDEFGHIJKLMNOPQRSTUVWXYZ punctuation! "*5
        raw=b"".join((json.dumps({"text":f"record {i:04d}"+text})+"\n").encode()for i in range(24))
        self.source.write_bytes(raw)
        self.sha=hashlib.sha256(raw).hexdigest()

    def create(self,name="vault"):
        path=self.root/name
        status=fixture.create_private_fixture(path,self.source,layout=deepcopy(fixture._LAYOUT),
            expected_source_sha256=self.sha,expected_decoded_sha256=self.sha,
            source_metadata={"repository":"SYNTHETIC_TEST_CANARY","revision":"test-only","shard":"source"},
            excluded_source_rows=(1,2,3))
        return path,status

    def test_creation_is_private_fixed_output_and_no_overwrite(self):
        output=io.StringIO()
        with contextlib.redirect_stdout(output),contextlib.redirect_stderr(output):
            path,status=self.create()
        self.assertEqual(output.getvalue(),"")
        self.assertEqual(status,public_preparation_status())
        self.assertNotIn("CANARY",json.dumps(status))
        self.assertEqual(stat.S_IMODE(path.stat().st_mode),0o700)
        self.assertEqual(stat.S_IMODE((path/fixture.FILE_NAME).stat().st_mode),0o600)
        before=(path/fixture.FILE_NAME).read_bytes()
        with self.assertRaises(fixture.PrivateFixtureError):self.create()
        self.assertEqual(before,(path/fixture.FILE_NAME).read_bytes())

    def test_fresh_entropy_changes_inputs_but_not_public_summary(self):
        first,status1=self.create("one");second,status2=self.create("two")
        a=fixture.load_private_fixture(first);b=fixture.load_private_fixture(second)
        self.assertEqual(status1,status2)
        self.assertNotEqual(a.private_payload()["initial_state"]["masters"],b.private_payload()["initial_state"]["masters"])
        self.assertNotIn("CANARY",repr(a))
        with self.assertRaises(TypeError):json.dumps(a)
        modified=a.private_payload();modified["entropy"]["master_seed_hex"]="00"*32
        self.assertNotEqual(a.private_payload(),modified)

    def test_padding_labels_existing_schedule_and_initial_state(self):
        path,_=self.create();payload=fixture.load_private_fixture(path).private_payload()
        data=payload["dataset"]
        self.assertEqual(len(data["records"]),8)
        self.assertEqual(len(data["padded_tokens"]),6144)
        self.assertGreaterEqual(data["record_count"],4)
        self.assertLessEqual(data["record_count"],8)
        self.assertTrue(all(r["source_row"]not in(1,2,3)for r in data["records"][:data["record_count"]]))
        tokens=data["padded_tokens"][:data["token_count"]]
        self.assertEqual(data["window_offsets"],fixture._offsets(tokens))
        covered=set()
        for batch in payload["batches"]:
            self.assertEqual(batch["labels"],batch["tokens"][1:]+[0])
            self.assertEqual(batch["loss_mask"],[1]*7+[0])
            covered.update(batch["tokens"][:7])
        self.assertEqual(covered,set(range(8)))
        self.assertEqual(payload["initial_state"]["m"]["words_hex"],["00000000"]*792)
        self.assertEqual(payload["initial_state"]["v"]["words_hex"],["00000000"]*792)

    def test_rejects_mutated_private_payload_without_value_diagnostics(self):
        path,_=self.create();payload=fixture.load_private_fixture(path).private_payload()
        changes=[]
        p=deepcopy(payload);p["dataset"]["UNPUBLISHED_KEY_CANARY"]="UNPUBLISHED_VALUE_CANARY";changes.append(p)
        p=deepcopy(payload);p["batches"][0]["tokens"][0]=True;changes.append(p)
        p=deepcopy(payload);p["initial_state"]["masters"]["layout"][0]["shape"][0]=True;changes.append(p)
        p=deepcopy(payload);p["initial_state"]["loader"]["window_offsets"][0]=False;changes.append(p)
        p=deepcopy(payload);p["entropy"]["training_seed_u32"]=True;changes.append(p)
        p=deepcopy(payload);p["entropy"]["training_seed_u32"]=float("nan");changes.append(p)
        p=deepcopy(payload);p["batches"][0]["labels"][0]=(p["batches"][0]["labels"][0]+1)%8;changes.append(p)
        p=deepcopy(payload);p["dataset"]["records"][-1]["padded_utf8_hex"]="ff"*256;changes.append(p)
        p=deepcopy(payload);p["initial_state"]["masters"]["words_hex"][0]="7fc00000";changes.append(p)
        for candidate in changes:
            with self.subTest():
                with self.assertRaises(fixture.PrivateFixtureError)as error:fixture.validate_private_fixture(candidate)
                self.assertNotIn("CANARY",str(error.exception))
        with self.assertRaises(fixture.PrivateFixtureError):fixture.validate_private_fixture({"schema":"deepseek-public-dataset-v1"})

    def test_existing_vault_and_file_permissions_and_hardlink_refuse(self):
        path,_=self.create();file=path/fixture.FILE_NAME
        file.chmod(0o644)
        with self.assertRaises(fixture.PrivateFixtureError):fixture.load_private_fixture(path)
        file.chmod(0o600);path.chmod(0o755)
        with self.assertRaises(fixture.PrivateFixtureError):fixture.load_private_fixture(path)
        path.chmod(0o700)
        os.link(file,self.root/"hardlink")
        with self.assertRaises(fixture.PrivateFixtureError):fixture.load_private_fixture(path)

    def test_symlink_git_worktree_and_unsafe_parent_refuse(self):
        link=self.root/"link";link.symlink_to(self.root,target_is_directory=True)
        with self.assertRaises(fixture.PrivateFixtureError):
            fixture.create_private_fixture(link/"vault",self.source,layout=fixture._LAYOUT,expected_source_sha256=self.sha)
        git=self.root/"repo";git.mkdir();(git/".git").write_text("gitdir: nonsecret synthetic worktree")
        with self.assertRaises(fixture.PrivateFixtureError):
            fixture.create_private_fixture(git/"vault",self.source,layout=fixture._LAYOUT,expected_source_sha256=self.sha)
        unsafe=self.root/"unsafe";unsafe.mkdir();unsafe.chmod(0o777)
        with self.assertRaises(fixture.PrivateFixtureError):
            fixture.create_private_fixture(unsafe/"vault",self.source,layout=fixture._LAYOUT,expected_source_sha256=self.sha)

    def test_fifo_and_fixture_symlink_refuse_without_blocking(self):
        path,_=self.create();file=path/fixture.FILE_NAME;file.unlink()
        os.mkfifo(file,0o600)
        with self.assertRaises(fixture.PrivateFixtureError):fixture.load_private_fixture(path)
        file.unlink();file.symlink_to(self.source)
        with self.assertRaises(fixture.PrivateFixtureError):fixture.load_private_fixture(path)

    def test_duplicate_float_and_unknown_fields_refuse_strict_load(self):
        path,_=self.create();file=path/fixture.FILE_NAME
        for raw in (b'{"schema":"secret-canary","schema":"again"}',b'{"x":NaN}',b'{"x":0.5}'):
            file.write_bytes(raw)
            with self.assertRaises(fixture.PrivateFixtureError)as error:fixture.load_private_fixture(path)
            self.assertNotIn("canary",str(error.exception))

    def test_source_integrity_failure_and_io_failure_leave_no_fixture(self):
        with self.assertRaises(fixture.PrivateFixtureError):
            fixture.create_private_fixture(self.root/"wrong-source",self.source,layout=fixture._LAYOUT,expected_source_sha256="0"*64)
        self.assertFalse((self.root/"wrong-source").exists())
        output=io.StringIO()
        with patch.object(fixture.os,"fsync",side_effect=OSError("SENSITIVE_FAILURE_CANARY")),contextlib.redirect_stdout(output),contextlib.redirect_stderr(output):
            with self.assertRaises(fixture.PrivateFixtureError)as error:self.create("io-fail")
        self.assertNotIn("CANARY",str(error.exception));self.assertEqual(output.getvalue(),"")
        self.assertFalse((self.root/"io-fail").exists())

    def test_source_fifo_is_refused_without_blocking(self):
        self.source.unlink();os.mkfifo(self.source,0o600)
        with self.assertRaises(fixture.PrivateFixtureError):self.create()
        self.assertFalse((self.root/"vault").exists())

    def test_real_zstd_output_bound_and_normal_decode(self):
        decoder=shutil.which("zstd")
        self.assertIsNotNone(decoder,"the pinned source fixture requires zstd")
        plain=self.source.read_bytes()
        compressed=subprocess.run([decoder,"-cq"],input=plain,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,check=True).stdout
        self.assertEqual(fixture._decode_zstd(compressed,decoder),plain)
        with patch.object(fixture,"MAX_DECODED_BYTES",128):
            with self.assertRaises(fixture.PrivateFixtureError):fixture._decode_zstd(compressed,decoder)


if __name__=="__main__":unittest.main()
