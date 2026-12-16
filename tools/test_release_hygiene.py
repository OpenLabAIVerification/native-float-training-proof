"""Offline regressions: no network, cloud commands, proofs or shared Git writes."""
from __future__ import annotations

import gzip
import hashlib
import importlib.util
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


export = module("public_export", ROOT / "tools/public_export_check.py")
package = module("package_source", ROOT / "gpu/deploy/package_source.py")
profile = module("tiny_profile", ROOT / "cpu/python/marin_fp8_cpu/tiny_transformer/reference_profile.py")


class HygieneTests(unittest.TestCase):
    def test_authorization_is_absent_from_arguments_environment_and_trace(self):
        secret = "dummy-offline-credential"
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            capture = root / "capture.json"
            curl = root / "curl"
            curl.write_text("#!/usr/bin/env python3\nimport json,os,sys\n"
                            "json.dump({'argv':sys.argv,'key_in_env':'RUNPOD_API_KEY' in os.environ,"
                            "'headers':sys.stdin.read()},open(os.environ['DUMMY_CAPTURE'],'w'))\nprint('{}')\n")
            curl.chmod(0o755)
            public_key = root / "public.pub"
            public_key.write_text("")
            env = dict(os.environ, PATH=str(root) + os.pathsep + os.environ["PATH"],
                       RUNPOD_API_KEY=secret, DUMMY_CAPTURE=str(capture))
            commands = [["list"], ["get", "--id", "offline"], ["delete", "--id", "offline"],
                        ["create", "--pubkey", str(public_key)]]
            for command in commands:
                with self.subTest(command=command):
                    result = subprocess.run(["bash", "-x", str(ROOT / "gpu/deploy/providers/runpod.sh"), *command],
                                            env=env, text=True, capture_output=True, check=True)
                    record = json.loads(capture.read_text())
                    self.assertFalse(record["key_in_env"])
                    self.assertNotIn(secret, " ".join(record["argv"]))
                    self.assertNotIn(secret, result.stdout + result.stderr)
                    self.assertEqual(record["headers"], "Authorization: Bearer " + secret + "\n")
            capture.unlink()
            env["RUNPOD_API_KEY"] = secret + "\ninvalid-header"
            result = subprocess.run(["bash", str(ROOT / "gpu/deploy/providers/runpod.sh"), "list"],
                                    env=env, text=True, capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(capture.exists())

    def test_packaging_uses_tracked_allowlist_and_refuses_keys_or_links(self):
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            (root / "prover").mkdir()
            (root / "prover/source.rs").write_text("// public source\n")
            (root / ".env").write_text("dummy local setting")
            (root / "experimental_results").mkdir()
            (root / "experimental_results/local.txt").write_text("local output")
            tracked = b"prover/source.rs\0experimental_results/local.txt\0"
            with patch.object(package.subprocess, "check_output", side_effect=lambda args: b"" if "--deleted" in args else tracked):
                self.assertEqual([v[0] for v in package.members(root)], ["prover/source.rs"])
            (root / "prover/.env").write_text("dummy")
            with patch.object(package.subprocess, "check_output", side_effect=lambda args: b"" if "--deleted" in args else b"prover/.env\0"):
                with self.assertRaises(ValueError):
                    list(package.members(root))
            (root / "prover/source.rs").unlink()
            (root / "prover/source.rs").symlink_to(root / ".env")
            with patch.object(package.subprocess, "check_output", side_effect=lambda args: b"" if "--deleted" in args else b"prover/source.rs\0"):
                with self.assertRaises(ValueError):
                    list(package.members(root))

    def test_scan_flags_named_developer_directories_on_shared_storage(self):
        issues = []
        export.inspect(b"/mnt/" + b"bigdisk/reviewer/build", "gate.sh", issues)
        self.assertEqual(issues, [{"path": "gate.sh", "finding": "personal-home-path"}])

    def test_scan_covers_private_metadata_without_echoing_it(self):
        # Use a fictitious denylist so the test itself is safe to publish.
        digest = lambda token: hashlib.sha256(token).hexdigest()
        with patch.object(export, "UPSTREAM_NAMES", {digest(b"private-source")}), \
             patch.object(export, "OLD_REVISIONS", {digest(b"f1a2b3c")}):
            for data, expected in [
                (b"org/" + b"Private-Source/tree", "upstream-identifier"),
                (b"f1a2b3c" + b"0" * 33, "pre-migration-revision"),
                (b"project@" + b"deadbeef:src/name.rs", "upstream-source-annotation"),
                (b"sprint_" + b"tree/src", "private-workspace-path"),
                (b"runs_" + b"freeze/example", "private-workspace-path"),
                (b"experiments/" + b"wp/S2/vectors", "private-workspace-path"),
                (b"tv-" + b"rp-test", "private-hostname"),
                (b"tv-" + b"h100-1", "private-hostname"),
                (b"person@" + b"gmail.com", "personal-email"),
            ]:
                with self.subTest(kind=expected):
                    issues = []
                    export.inspect(gzip.compress(data), "sample.gz", issues)
                    self.assertIn(expected, [issue["finding"] for issue in issues])
                    self.assertNotIn(data.decode(), json.dumps(issues))
            self.assertFalse(list(export.metadata_findings(b"contact@example.org archive:status")))
            issues = []
            label = export.check_member_name("private-source/code", "private-source/code", issues)
            self.assertEqual(label, "<redacted-name>")
            self.assertNotIn("private-source", json.dumps(issues))

    def test_history_and_worktree_have_separate_results(self):
        # Build two synthetic commits in a temporary repository. The removed
        # blob and both original addresses must remain detectable only in history.
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            public = "tester@users.noreply.github.com"
            personal = "tester@example.org"
            def git(*args, data=b"", email=public):
                env = dict(PATH=os.environ["PATH"], HOME=directory, GIT_CONFIG_NOSYSTEM="1",
                           GIT_AUTHOR_NAME="Tester", GIT_COMMITTER_NAME="Tester",
                           GIT_AUTHOR_EMAIL=email, GIT_COMMITTER_EMAIL=email)
                return subprocess.check_output(["git", "-C", directory, *args], input=data, env=env).strip()
            git("init", "--quiet")
            blob = git("hash-object", "-w", "--stdin", data=gzip.compress(b"tv-" + b"build9"))
            tree = git("mktree", data=b"100644 blob " + blob + b"\tremoved.gz\n")
            old = git("commit-tree", tree, "-m", "old", email=personal).decode()
            tip = git("commit-tree", git("mktree"), "-p", old, "-m", "new").decode()
            self.assertEqual(export.scan(root)["history_status"], "not-scanned")
            report = export.scan(root, history_refs=[tip])
            self.assertEqual(report["worktree_status"], "pass")
            self.assertEqual(report["history_status"], "blocked")
            self.assertEqual(report["status"], "blocked")
            self.assertEqual(report["history_commits"], 2)
            self.assertEqual(report["history_blobs"], 1)
            self.assertEqual({issue["finding"] for issue in report["issues"]},
                             {"author-email-needs-review", "committer-email-needs-review", "private-hostname"})
            self.assertNotIn(personal, json.dumps(report))
            bounded = export.scan(root, history_refs=[tip], history_base=old, history_only=True)
            self.assertEqual(bounded["worktree_status"], "not-scanned")
            self.assertEqual(bounded["worktree_files"], 0)
            self.assertEqual(bounded["history_status"], "pass")
            self.assertEqual(bounded["history_commits"], 1)
            self.assertEqual(bounded["history_base"], old)
            with self.assertRaises(ValueError):
                export.scan(root, history_only=True)
            (root / ".git" / "shallow").write_text(tip + "\n")
            shallow = export.scan(root, history_refs=[tip], history_only=True)
            self.assertEqual(shallow["history_status"], "blocked")
            self.assertEqual(shallow["issues"][0]["finding"], "incomplete-shallow-history")

    def test_scan_decompresses_history_content_and_fails_at_resource_limit(self):
        personal = b"/" + b"Users" + b"/reviewer/private-work"
        issues = []
        export.inspect(gzip.compress(personal), "historical.gz", issues)
        self.assertEqual(issues[0]["finding"], "personal-home-path")
        self.assertTrue(issues[0]["path"].endswith("!gzip"))
        with patch.object(export, "LIMIT", 64):
            issues = []
            export.inspect(gzip.compress(b"a" * 128), "bounded.gz", issues)
            self.assertEqual(issues[0]["finding"], "scan-limit-exceeded")

    def test_profile_normalization_keeps_compiler_controls_and_import_roots(self):
        source, dependencies = pathlib.Path("/reference/source"), pathlib.Path("/reference/dependencies")
        env = {"PYTHONPATH": str(source / "lib/haliax/src") + ":" + str(dependencies / "lib/rigging/src"),
               "JAX_COMPILATION_CACHE_DIR": "/reference/local-cache",
               "XLA_FLAGS": "--xla_cpu_multi_thread_eigen=false --xla_dump_to=/reference/local-dumps",
               "OMP_NUM_THREADS": "4"}
        normalized = profile.portable_environment(env, source, dependencies)
        self.assertEqual(normalized["OMP_NUM_THREADS"], "4")
        self.assertEqual(normalized["XLA_FLAGS"], "--xla_cpu_multi_thread_eigen=false --xla_dump_to=${EVIDENCE_ROOT}/native-dumps")
        self.assertEqual(normalized["PYTHONPATH"], "${MARIN_SOURCE}/lib/haliax/src:${SOURCE_DEPENDENCIES}/lib/rigging/src")
        with self.assertRaises(ValueError):
            profile.portable_environment({"PYTHONPATH": "/unapproved/imports"}, source, dependencies)

    def test_profiles_fixtures_harnesses_and_provenance_are_consistent(self):
        base = ROOT / "cpu/python/marin_fp8_cpu"
        fresh = base / "tiny_transformer/CPU_REFERENCE.json"
        data = json.loads(fresh.read_text())
        self.assertEqual(fresh.read_bytes(), (ROOT / "cpu/verifier/zkml-reduction/tests/fixtures/tiny_transformer/cpu_reference.json").read_bytes())
        for name, expected in data["harness_sha256"].items():
            self.assertEqual(hashlib.sha256((fresh.parent / name).read_bytes()).hexdigest(), expected, name)
        record = json.loads((base / "PUBLIC_PROFILE_PROVENANCE.json").read_text())
        for name, entry in record["files"].items():
            self.assertEqual(hashlib.sha256((ROOT / name).read_bytes()).hexdigest(), entry["public_file_sha256"], name)
        for name in ["CPU_REFERENCE", "CARRIED_REFERENCE"]:
            path = fresh.with_name(name + ".json")
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), path.with_suffix(".sha256").read_text().strip())
        linear = json.loads((base / "CPU_REFERENCE.json").read_text())
        encoded = json.dumps(linear, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        self.assertEqual(hashlib.sha256(encoded).hexdigest(), (base / "CPU_REFERENCE.sha256").read_text().strip())
        for name, expected in linear["local_source_sha256"].items():
            self.assertEqual(hashlib.sha256((base / name).read_bytes()).hexdigest(), expected, name)
        carried = json.loads(fresh.with_name("CARRIED_REFERENCE.json").read_text())
        encoded = (json.dumps(carried["carried_capture_profile"], indent=2, sort_keys=True) + "\n").encode()
        self.assertEqual(hashlib.sha256(encoded).hexdigest(), carried["carried_capture_profile_sha256"])

    def test_workflows_require_self_hosted_runners_and_cancel_superseded_work(self):
        for name in ["ci.yml", "fasr-gpu-cpu.yml"]:
            text = (ROOT / ".github/workflows" / name).read_text()
            selections = [line.split(":", 1)[1].strip() for line in text.splitlines() if line.lstrip().startswith("runs-on:")]
            self.assertTrue(selections)
            self.assertTrue(all(value.startswith("[self-hosted,") for value in selections))
            self.assertIn("concurrency:\n", text)
            self.assertIn("cancel-in-progress: true", text)
            self.assertIn("github.event.pull_request.number || github.ref", text)
            self.assertIn("github.event.pull_request.head.repo.full_name == github.repository", text)


if __name__ == "__main__":
    unittest.main()
