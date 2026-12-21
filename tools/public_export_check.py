#!/usr/bin/env python3
"""Read-only check for release metadata and private keys in exports.

Default: tracked worktree files. --include-untracked includes nonignored new
files. --history-ref also checks author/committer emails and reachable Git blobs,
including deleted files and gzip/zip members. Repeat for every published ref.
--history-only skips the worktree and requires a complete clone.
--history-base bounds an inventory to a revision range and is reported as such.
No Git objects, refs, files, staging area or hosted copies are changed. A clean
result covers these explicit patterns, not every possible secret or identifier.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import pathlib
import re
import subprocess
import zipfile


PATTERNS = {
    "personal-home-path": re.compile(rb"/(?:Users|home|mnt/bigdisk)/[A-Za-z0-9_.-]+/"),
    "host-capacity-record": re.compile(rb'"(?:cpu_model_record|physical_memory_bytes_record|logical_cpus)"\s*:'),
    "upstream-source-annotation": re.compile(rb"[\w.-]@[0-9a-fA-F]{7,40}:(?=[\w./-])"),
    "private-workspace-path": re.compile(rb"(?i)\b(?:sprint[_-]tree|runs[_-]freeze|experiments[/\\]wp[/\\]S\d+)\b"),
    "private-hostname": re.compile(rb"(?i)\btv-(?:build\d+|rp-[\w-]+|h100-\d+)\b"),
    "personal-email": re.compile(rb"(?i)@(?:gmail|hotmail|icloud|outlook|yahoo)\.com\b"),
    "private-key": re.compile(rb"-----BEGIN (?:[A-Z ]+ )?PRIVATE KEY-----"),
}
LIMIT = 32 * 1024 * 1024
CREDENTIAL_NAMES = {".env", ".aws", ".ssh", "credentials", "credentials.json", "id_rsa", "id_ed25519"}


# Match the known upstream organization, repo, branches and seven-hex-digit
# revision prefixes without reproducing them in this public file. These are
# equality filters, not a confidentiality mechanism. Hash lower-case ASCII.
UPSTREAM_NAMES = {
    "28fcd7641269a289df64924e3a7b86abe56db57ba895e750b85de3c97ca583ff",
    "03f3835dc1274ff063da5fd33a9e4383d02323d3a794514b22849545c2719b15",
    "e644b952aa6c4eb17a93f58a1fd1fda9bdee06bc907b7ff70272e8f5b8784cad",
    "915b2ae034b4ccee081fe177f051478809f8b15c6a95800b64e501bb2e7c061f",
    "6b1d42b2e157df6e6207a88bf0f1b39defce734091e8ec24100ca00d1dfab8eb",
}
OLD_REVISIONS = {
    "7996f1c118543232181b9c802d01f8d7e046d342e913c20bb040df4affb8028f",
    "d77346a254d12efbd78c1a07ab8402931027c577414f2b3115fc66578777d999",
    "7069566a173d25cc0d9704141d9905f58fb622484f085b2fdba4704867487468",
    "0f0ea67f5cdf4e8b237c7d00b93544db4d648d9d7e5744b23f2aa3a07f12e398",
    "0025479f269ff91c97c1607a1945a7f17f71036837558a7545e5ad1061400d93",
    "488a0dad96124d136d94465cab46edc4db02da3d65b5a1ebb2be8e98aca5db76",
    "fdb163f489b039a8fccc1dcb602be55aa524ff2ea727a6b380c46973fc3f498c",
    "008f3c6f8732eca519a75e2ebac9a399a1cc67a21e418c91fa341e7728188de1",
    "9f16a565e0b88c9e3c20078f56b726125d41acb9a6844d461bdb9d6933b4f116",
    "94e492589a4e984e06e9956261edd4ea16dceecea457015d945c6b34bd86c0a4",
    "358602c8e2d3f06e320742c296502621505941f0be936a8589b9ff8912c95e7a",
    "aa9393f0e43c2fe791b5c3b5509621aa5f74f224f12b816762f0fd6e7f742c47",
}
NAME_TOKEN = re.compile(rb"\b[a-zA-Z0-9]+(?:[-_][a-zA-Z0-9]+)+\b")
HEX_TOKEN = re.compile(rb"\b([a-fA-F0-9]{7})[a-fA-F0-9]{0,33}\b")


def metadata_findings(data):
    for name, pattern in PATTERNS.items():
        if pattern.search(data):
            yield name
    if any(hashlib.sha256(m[0].lower()).hexdigest() in UPSTREAM_NAMES for m in NAME_TOKEN.finditer(data)):
        yield "upstream-identifier"
    if any(hashlib.sha256(m[1].lower()).hexdigest() in OLD_REVISIONS for m in HEX_TOKEN.finditer(data)):
        yield "pre-migration-revision"


def inspect(data, label, issues, depth=0):
    if len(data) > LIMIT or depth > 4:
        issues.append({"path": label, "finding": "scan-limit-exceeded"})
        return
    for name in metadata_findings(data):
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


def check_member_name(name, label, issues):
    # A private identifier in a filename must not end up in the report.
    findings = list(metadata_findings(name.encode()))
    if findings:
        label = label.removesuffix(name) + "<redacted-name>"
        issues.extend({"path": label, "finding": finding} for finding in findings)
    if any(p.lower() in CREDENTIAL_NAMES or p.lower().startswith(".env.") for p in pathlib.PurePosixPath(name).parts):
        issues.append({"path": label, "finding": "credential-like-member"})
    return label


def check_history(root, refs, base, issues):
    def resolve(ref):
        return git(root, "rev-parse", "--verify", "--end-of-options", ref + "^{commit}").decode().strip()

    if git(root, "rev-parse", "--is-shallow-repository").strip() == b"true":
        issues.append({"path": "history", "finding": "incomplete-shallow-history"})
        return 0, 0
    revisions = [resolve(ref) for ref in refs]
    if base:
        revisions.append("^" + resolve(base))
    # Use the raw headers. A mailmap can hide the address in normal Git output.
    headers = git(root, "log", "--no-show-signature", "--format=%H%x00%ae%x00%ce", *revisions).splitlines()
    for header in headers:
        commit, author, committer = header.split(b"\0")
        for role, address in (("author", author), ("committer", committer)):
            address = address.lower()
            if address != b"noreply@github.com" and not address.endswith(b"@users.noreply.github.com"):
                issues.append({"path": "commit:" + commit.decode(), "finding": role + "-email-needs-review"})

    objects = {}
    for line in git(root, "rev-list", "--objects", *revisions).decode().splitlines():
        oid, _, name = line.partition(" ")
        if name:
            objects[oid] = name
    # Batch object metadata before reading any content so the byte limit
    # applies to historical files too, even for large deleted blobs.
    info = subprocess.check_output(["git", "-C", str(root), "cat-file", "--batch-check"],
                                   input=b"".join(oid.encode() + b"\n" for oid in objects))
    blobs = 0
    with subprocess.Popen(["git", "-C", str(root), "cat-file", "--batch"],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as reader:
        for line in info.decode().splitlines():
            oid, kind, size = line.split()
            if kind != "blob":
                continue
            blobs += 1
            name = objects[oid]
            label = check_member_name(name, "history:" + oid + ":" + name, issues)
            if int(size) > LIMIT:
                issues.append({"path": label, "finding": "scan-limit-exceeded"})
                continue
            reader.stdin.write(oid.encode() + b"\n")
            reader.stdin.flush()
            if reader.stdout.readline().decode().strip() != line:
                raise ValueError("Git history object changed during scan")
            data = reader.stdout.read(int(size))
            if len(data) != int(size) or reader.stdout.read(1) != b"\n":
                raise ValueError("incomplete Git history object")
            inspect(data, label, issues)
        reader.stdin.close()
        if reader.wait():
            raise ValueError("Git history read failed")
    return len(headers), blobs


def check_worktree(root, include_untracked, issues):
    args = ["ls-files", "-z", "--cached"]
    if include_untracked:
        args += ["--others", "--exclude-standard"]
    names = sorted(set(git(root, *args).decode().split("\0")) - {""})
    deleted = set(git(root, "ls-files", "--deleted", "-z").decode().split("\0"))
    names = [name for name in names if name not in deleted]
    for name in names:
        path = root / name
        label = check_member_name(name, name, issues)
        if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
            issues.append({"path": label, "finding": "symlink-or-escaping-member"})
        elif not path.is_file():
            issues.append({"path": label, "finding": "missing-member"})
        elif path.stat().st_size > LIMIT:
            issues.append({"path": label, "finding": "scan-limit-exceeded"})
        else:
            inspect(path.read_bytes(), label, issues)
    return len(names)


def scan(root, include_untracked=False, history_refs=(), history_base=None, history_only=False):
    if history_only and (include_untracked or not history_refs):
        raise ValueError("history-only requires a history ref and excludes the worktree")
    issues = []
    file_count = 0
    worktree_status = "not-scanned"
    if not history_only:
        file_count = check_worktree(root, include_untracked, issues)
        worktree_status = "blocked" if issues else "pass"
    history_status = "not-scanned"
    commits = blobs = 0
    if history_refs:
        history_issues = []
        commits, blobs = check_history(root, history_refs, history_base, history_issues)
        history_status = "blocked" if history_issues else "pass"
        issues.extend(history_issues)
    return {"status": "blocked" if issues else "pass",
            "worktree_status": worktree_status, "worktree_files": file_count,
            "history_status": history_status, "history_commits": commits, "history_blobs": blobs,
            "history_refs": list(history_refs), "history_base": history_base, "issues": issues,
            "scope": "Known path, host, contact, upstream and key patterns, bounded gzip/zip contents, "
                     "and selected Git history only. No history rewrite or exhaustive secret certification."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=pathlib.Path, default=pathlib.Path(__file__).resolve().parents[1])
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--include-untracked", action="store_true")
    scope.add_argument("--history-only", action="store_true")
    parser.add_argument("--history-ref", action="append", default=[])
    parser.add_argument("--history-base")
    args = parser.parse_args()
    if args.history_base and not args.history_ref:
        parser.error("--history-base requires --history-ref")
    if args.history_only and not args.history_ref:
        parser.error("--history-only requires --history-ref")
    report = scan(args.root.resolve(), args.include_untracked, args.history_ref, args.history_base, args.history_only)
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["status"] == "pass" else 1)


if __name__ == "__main__":
    main()
