"""Independent source-boundary tests using public synthetic canaries only."""
from copy import deepcopy
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from . import private_fixture as fixture
from .private_contract import public_preparation_status


class CompressedSourceSafetyTests(unittest.TestCase):
    def setUp(self):
        self.temporary=tempfile.TemporaryDirectory(prefix="tiny792-independent-safety-",dir="/private/tmp")
        self.addCleanup(self.temporary.cleanup)
        self.root=Path(self.temporary.name)
        self.decoder=shutil.which("zstd")
        if self.decoder is None:
            self.fail("The targeted source-decoder tests require the pinned zstd executable")
        text="SYNTHETIC_SOURCE_CANARY abcdefghijklmnopqrstuvwxyz 01234567! "*6
        self.raw=b"".join((json.dumps({"text":f"nonsecret record {i}: "+text})+"\n").encode()
                           for i in range(192))
        self.assertGreater(len(self.raw),65536)
        completed=subprocess.run([self.decoder,"-q","-c"],input=self.raw,stdout=subprocess.PIPE,
                                 stderr=subprocess.PIPE,timeout=10,check=True)
        self.compressed=completed.stdout

    def create(self,name,source_bytes):
        source=self.root/(name+".zst")
        source.write_bytes(source_bytes)
        return fixture.create_private_fixture(self.root/name,source,
            layout=deepcopy(fixture._LAYOUT),
            expected_source_sha256=hashlib.sha256(source_bytes).hexdigest(),
            expected_decoded_sha256=hashlib.sha256(self.raw).hexdigest(),
            source_metadata={"repository":"SYNTHETIC_SOURCE_CANARY","revision":"nonsecret-test","shard":"synthetic"})

    def refused_without_disclosure(self,name,source_bytes):
        output=io.StringIO()
        with contextlib.redirect_stdout(output),contextlib.redirect_stderr(output):
            with self.assertRaises(fixture.PrivateFixtureError) as caught:
                self.create(name,source_bytes)
        self.assertEqual(output.getvalue(),"")
        self.assertNotIn("CANARY",str(caught.exception))
        self.assertNotIn(str(self.root),str(caught.exception))
        self.assertFalse((self.root/name).exists())

    def test_real_zstd_roundtrip_remains_prover_only(self):
        output=io.StringIO()
        with contextlib.redirect_stdout(output),contextlib.redirect_stderr(output):
            status=self.create("compressed-success",self.compressed)
            value=fixture.load_private_fixture(self.root/"compressed-success")
        self.assertEqual(status,public_preparation_status())
        self.assertEqual(output.getvalue(),"")
        self.assertNotIn("CANARY",repr(value))
        self.assertNotIn("CANARY",json.dumps(status))
        self.assertEqual(value.private_payload()["provenance"]["source_codec"],"zstd-jsonl")

    def test_decompressed_output_limit_refuses_before_publishing_vault(self):
        with patch.object(fixture,"MAX_DECODED_BYTES",65536):
            self.refused_without_disclosure("bounded-expansion",self.compressed)

    def test_malformed_and_truncated_frames_refuse_without_decoder_stderr(self):
        for name,value in (("malformed",b"\x28\xb5\x2f\xfdSYNTHETIC_CORRUPTION_CANARY"),
                           ("truncated",self.compressed[:-6])):
            with self.subTest(case=name):
                self.refused_without_disclosure(name,value)

    def test_fifo_source_open_is_nonblocking_and_refuses(self):
        source=self.root/"source-fifo";os.mkfifo(source,0o600)
        actual_open=fixture.os.open
        source_flags=[]
        def guarded_open(path,flags,*args,**kwargs):
            if os.fspath(path)==str(source):
                source_flags.append(flags)
                if not flags&os.O_NONBLOCK:
                    raise OSError("SYNTHETIC_BLOCK_GUARD_CANARY")
            return actual_open(path,flags,*args,**kwargs)
        output=io.StringIO()
        with patch.object(fixture.os,"open",side_effect=guarded_open),contextlib.redirect_stdout(output),contextlib.redirect_stderr(output):
            with self.assertRaises(fixture.PrivateFixtureError) as caught:
                fixture.create_private_fixture(self.root/"fifo-refusal",source,
                    layout=deepcopy(fixture._LAYOUT),expected_source_sha256="0"*64)
        self.assertEqual(len(source_flags),1)
        self.assertTrue(source_flags[0]&os.O_NONBLOCK)
        self.assertEqual(output.getvalue(),"")
        self.assertNotIn("CANARY",str(caught.exception))
        self.assertFalse((self.root/"fifo-refusal").exists())


if __name__=="__main__":unittest.main()
