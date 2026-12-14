#!/usr/bin/env python3
"""Package reviewed tracked GPU source, never a recursive local worktree.

Writes a gzip tar stream to stdout, or lists members with --list. This command
does not connect to a host, provision compute, or execute a bootstrap script.
New files must be tracked before they can enter a deployment package.
"""
from __future__ import annotations

import argparse
import io
import pathlib
import re
import subprocess
import sys
import tarfile


ROOT = pathlib.Path(__file__).resolve().parents[1]
TOP_FILES = {"Cargo.toml", "Cargo.lock", "pyproject.toml", "uv.lock", ".python-version", "README.md"}
SOURCE_DIRS = {"prover", "verifier", "experimental_setup", "scripts", "deploy"}
# The CPU smoke script lints this exact public measurement fixture. It is log
# evidence only, not proof archives; no other local results directory is sent.
LOG_FIXTURE = pathlib.PurePosixPath("experimental_results/02_proved_training_h100_sxm")
PRIVATE_NAMES = {".env", ".aws", ".ssh", "credentials", "credentials.json", "id_rsa", "id_ed25519"}
PRIVATE_SUFFIXES = {".pem", ".key", ".p12", ".pfx"}
PRIVATE_KEY = re.compile(rb"-----BEGIN (?:[A-Z ]+ )?PRIVATE KEY-----")


def members(root: pathlib.Path):
    root = root.resolve()
    raw = subprocess.check_output(["git", "-C", str(root), "ls-files", "-z", "--", "."])
    deleted = set(subprocess.check_output(["git", "-C", str(root), "ls-files", "--deleted", "-z", "--", "."]).decode().split("\0"))
    for name in sorted(raw.decode().split("\0")):
        if not name or name in deleted:
            continue
        relative = pathlib.PurePosixPath(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("invalid source member")
        if relative.parts[0] not in SOURCE_DIRS and name not in TOP_FILES and LOG_FIXTURE not in relative.parents:
            continue
        # Even an accidentally tracked credential must never be sent.
        if any(p.lower() in PRIVATE_NAMES or p.lower().startswith(".env.") for p in relative.parts):
            raise ValueError(f"credential-like source member refused: {name}")
        if relative.suffix.lower() in PRIVATE_SUFFIXES:
            raise ValueError(f"credential-like source member refused: {name}")
        path = root / name
        if any(p.is_symlink() for p in [path, *path.parents] if p != root.parent):
            raise ValueError(f"symlink source member refused: {name}")
        if not path.is_file() or not path.resolve().is_relative_to(root.resolve()):
            raise ValueError(f"missing or escaping source member: {name}")
        data = path.read_bytes()
        if PRIVATE_KEY.search(data):
            raise ValueError(f"private key material refused: {name}")
        yield name, path, data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=pathlib.Path, default=ROOT)
    parser.add_argument("--list", action="store_true")
    opts = parser.parse_args()
    # Validate every member before writing any archive bytes to a remote pipe.
    files = list(members(opts.root.resolve()))
    if opts.list:
        print("\n".join(name for name, _, _ in files))
        return
    with tarfile.open(fileobj=sys.stdout.buffer, mode="w|gz") as archive:
        for name, path, data in files:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            info.mode = 0o755 if path.stat().st_mode & 0o111 else 0o644
            info.mtime = 0
            archive.addfile(info, io.BytesIO(data))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        print(f"Package refused: {error}", file=sys.stderr)
        raise SystemExit(2)
