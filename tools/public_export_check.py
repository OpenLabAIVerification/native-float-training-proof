#!/usr/bin/env python3
"""Read-only check for personal paths, host records and private keys in exports.

Default: tracked worktree files. --include-untracked includes nonignored new
files. --history-ref scans reachable Git blobs, including deleted files and
gzip/zip members. Repeat it for EVERY branch/tag intended for publication.
--history-base bounds an inventory to a revision range and is reported as such.
No Git objects, refs, files, staging area or hosted copies are changed. A clean
result covers these explicit patterns, not every possible secret or identifier.
"""
from __future__ import annotations

import argparse
import gzip
import io
import json
import pathlib
import re
import subprocess
import zipfile


PATTERNS = {
    "personal-home-path": re.compile(rb"/(?:Users|home|mnt/bigdisk)/[A-Za-z0-9_.-]+/"),
    "host-capacity-record": re.compile(rb'"(?:cpu_model_record|physical_memory_bytes_record|logical_cpus)"\s*:'),
    "private-key": re.compile(rb"-----BEGIN (?:[A-Z ]+ )?PRIVATE KEY-----"),
}
LIMIT = 32 * 1024 * 1024
CREDENTIAL_NAMES = {".env", ".aws", ".ssh", "credentials", "credentials.json", "id_rsa", "id_ed25519"}


def inspect(data, label, issues, depth=0):
    if len(data) > LIMIT or depth > 4:
        issues.append({"path": label, "finding": "scan-limit-exceeded"})
        return
    for name, pattern in PATTERNS.items():
        if pattern.search(data):
            issues.append({"path": label, "finding": name})
    try:
        if data.startswith(b"\x1f\x8b"):
            with gzip.GzipFile(fileobj=io.BytesIO(data)) as stream:
                inspect(stream.read(LIMIT + 1), label + "!gzip", issues, depth + 1)
        elif data.startswith(b"PK\x03\x04"):
            total = 0
            with zipfile.ZipFile(io.BytesIO(data)) as archive:
                for info in archive.infolist():
                    total += info.file_size
                    if total > LIMIT:
                        raise ValueError("archive scan limit exceeded")
                    inspect(info.filename.encode(), label + "!member-name", issues, depth + 1)
                    inspect(archive.read(info), label + "!member", issues, depth + 1)
    except (OSError, EOFError, ValueError, zipfile.BadZipFile, RuntimeError):
        issues.append({"path": label, "finding": "unreadable-or-oversized-archive"})


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args])


def scan(root, include_untracked=False, history_refs=(), history_base=None):
    issues = []
    args = ["ls-files", "-z", "--cached"]
    if include_untracked:
        args += ["--others", "--exclude-standard"]
    names = sorted(set(git(root, *args).decode().split("\0")) - {""})
    deleted = set(git(root, "ls-files", "--deleted", "-z").decode().split("\0"))
    names = [name for name in names if name not in deleted]
    for name in names:
        path = root / name
        if any(p.lower() in CREDENTIAL_NAMES or p.lower().startswith(".env.") for p in pathlib.PurePosixPath(name).parts):
            issues.append({"path": name, "finding": "credential-like-member"})
        if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
            issues.append({"path": name, "finding": "symlink-or-escaping-member"})
        elif not path.is_file():
            issues.append({"path": name, "finding": "missing-member"})
        elif path.stat().st_size > LIMIT:
            issues.append({"path": name, "finding": "scan-limit-exceeded"})
        else:
            inspect(path.read_bytes(), name, issues)
    blobs = {}
    for ref in history_refs:
        # Resolve revision arguments before passing a range to rev-list.
        tip = git(root, "rev-parse", "--verify", ref + "^{commit}").decode().strip()
        revisions = [tip]
        if history_base:
            base = git(root, "rev-parse", "--verify", history_base + "^{commit}").decode().strip()
            revisions.append("^" + base)
        for line in git(root, "rev-list", "--objects", *revisions).decode().splitlines():
            oid, _, name = line.partition(" ")
            if name and git(root, "cat-file", "-t", oid).strip() == b"blob":
                blobs[oid] = name
    for oid, name in blobs.items():
        label = "history:" + oid + ":" + name
        if int(git(root, "cat-file", "-s", oid)) > LIMIT:
            issues.append({"path": label, "finding": "scan-limit-exceeded"})
        else:
            inspect(git(root, "cat-file", "blob", oid), label, issues)
    return {"status": "pass" if not issues else "blocked", "worktree_files": len(names),
            "history_blobs": len(blobs), "history_refs": list(history_refs),
            "history_base": history_base, "issues": issues,
            "scope": "Known personal path/host/key patterns, including bounded gzip/zip contents; no history rewrite or exhaustive secret certification"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=pathlib.Path, default=pathlib.Path(__file__).resolve().parents[1])
    parser.add_argument("--include-untracked", action="store_true")
    parser.add_argument("--history-ref", action="append", default=[])
    parser.add_argument("--history-base")
    args = parser.parse_args()
    if args.history_base and not args.history_ref:
        parser.error("--history-base requires --history-ref")
    report = scan(args.root.resolve(), args.include_untracked, args.history_ref, args.history_base)
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["status"] == "pass" else 1)


if __name__ == "__main__":
    main()
