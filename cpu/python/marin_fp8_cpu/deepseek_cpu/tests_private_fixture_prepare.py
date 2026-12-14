"""Synthetic CLI boundary tests; never prepare or print a real private fixture."""
import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest

from .private_contract import public_contract
from .private_fixture_prepare import _private_source_config,main


def config():
    return {'source_shard':'/synthetic/private/source','expected_source_sha256':'1'*64,
            'expected_decoded_sha256':'2'*64,'source_metadata':{'repository':'synthetic','revision':'synthetic','shard':'synthetic'},
            'excluded_source_rows':[1,2,3]}


class PrivatePreparationBoundaryTests(unittest.TestCase):
    def test_contract_command_contains_only_the_fixed_public_contract(self):
        stdout,stderr=io.StringIO(),io.StringIO()
        with contextlib.redirect_stdout(stdout),contextlib.redirect_stderr(stderr):
            self.assertEqual(main(['contract']),0)
        self.assertEqual(json.loads(stdout.getvalue()),public_contract())
        self.assertEqual(stderr.getvalue(),'')

    def test_cli_failures_do_not_echo_private_arguments(self):
        marker='synthetic-sensitive-cli-marker'
        cases=[['contract','--vault',marker],['prepare','--vault',marker],
               ['check','--vault',marker,'--private-source-config',marker],
               [marker],['--unknown-'+marker]]
        for argv in cases:
            stdout,stderr=io.StringIO(),io.StringIO()
            with self.subTest(argv_kind=argv[0]),contextlib.redirect_stdout(stdout),contextlib.redirect_stderr(stderr):
                self.assertEqual(main(argv),2)
            self.assertEqual(stdout.getvalue(),'')
            self.assertEqual(stderr.getvalue(),'Private fixture preparation/check refused.\n')
            self.assertNotIn(marker,stderr.getvalue())

    def test_source_config_permissions_types_git_and_links(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory).resolve();path=root/'source.private.json'
            path.write_text(json.dumps(config()));path.chmod(0o600)
            self.assertEqual(_private_source_config(path),config())
            path.chmod(0o644)
            with self.assertRaises(ValueError):_private_source_config(path)
            path.chmod(0o600)
            link=root/'link';link.symlink_to(path)
            with self.assertRaises(ValueError):_private_source_config(link)
            hardlink=root/'hardlink';os.link(path,hardlink)
            with self.assertRaises(ValueError):_private_source_config(path)
            hardlink.unlink()
            (root/'.git').mkdir()
            with self.assertRaises(ValueError):_private_source_config(path)
            (root/'.git').rmdir()
            candidate=config();candidate['excluded_source_rows']=[True]
            path.write_text(json.dumps(candidate));path.chmod(0o600)
            with self.assertRaises(ValueError):_private_source_config(path)

    def test_source_config_duplicate_and_unbounded_payloads_refuse(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory).resolve()/'source.private.json'
            for raw in ('{"schema":1,"schema":2}','{"secret":NaN}',
                        json.dumps({**config(),'unknown':'synthetic-secret'}),' '*16385):
                path.write_text(raw);path.chmod(0o600)
                with self.assertRaises(ValueError):_private_source_config(path)


if __name__=='__main__':unittest.main()
