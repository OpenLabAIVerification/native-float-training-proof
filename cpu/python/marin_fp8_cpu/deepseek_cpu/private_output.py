"""Retained-directory storage for trusted prover-only training captures.

This is local access control, not encryption or a cryptographic hiding claim.
No private path or content is included in an exception or representation.
"""
from __future__ import annotations

import json
import os
import re
import stat
from pathlib import Path

from .private_fixture import _absolute_path, _directory_policy, _open_directory

MAX_CAPTURE_BYTES = 64 << 20
_NAME = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,95}\Z")


class PrivateOutputError(ValueError):
    pass


class PrivateOutput:
    """Create an exclusive 0700 directory under an existing private parent.

    Writes use the retained directory descriptor, rather than reopening an
    untrusted pathname. Callers are trusted prover code; JSON contents are not
    approved as public output by this class.
    """

    def __init__(self, path):
        self._fd = None
        self._path = None
        parent_fd = None
        try:
            path = _absolute_path(path)
            if not _NAME.fullmatch(path.name):
                raise PrivateOutputError("private output rejected")
            parent_fd = _open_directory(path.parent, private=True)
            os.mkdir(path.name, mode=0o700, dir_fd=parent_fd)
            fd = os.open(path.name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                         dir_fd=parent_fd)
            try:
                _directory_policy(fd, private=True)
                os.fsync(parent_fd)
            except BaseException:
                os.close(fd)
                raise
            self._fd, self._path = fd, path
        except Exception:
            raise PrivateOutputError("private output rejected") from None
        finally:
            if parent_fd is not None:
                os.close(parent_fd)

    def __repr__(self):
        return "<PrivateOutput prover-only>"

    def _check(self):
        if self._fd is None:
            raise PrivateOutputError("private output closed")
        _directory_policy(self._fd, private=True)

    def write_json(self, name, payload):
        """Publish one new owned 0600 file; refuse every existing name."""
        fd = None
        created = False
        try:
            self._check()
            if type(name) is not str or not _NAME.fullmatch(name):
                raise PrivateOutputError("private output rejected")
            raw = (json.dumps(payload, sort_keys=True, separators=(",", ":"),
                              allow_nan=False, ensure_ascii=True) + "\n").encode()
            if len(raw) > MAX_CAPTURE_BYTES:
                raise PrivateOutputError("private output rejected")
            fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                         0o600, dir_fd=self._fd)
            created = True
            info = os.fstat(fd)
            if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
                    or stat.S_IMODE(info.st_mode) != 0o600 or info.st_nlink != 1):
                raise PrivateOutputError("private output rejected")
            with os.fdopen(fd, "wb") as stream:
                fd = None
                stream.write(raw)
                stream.flush()
                os.fsync(stream.fileno())
            os.fsync(self._fd)
        except Exception:
            if fd is not None:
                os.close(fd)
            if created:
                try:
                    os.unlink(name, dir_fd=self._fd)
                except OSError:
                    pass
            raise PrivateOutputError("private output rejected") from None

    def prover_path(self):
        """Explicit local capability for tools needing a filesystem directory."""
        self._check()
        try:
            named = os.stat(self._path, follow_symlinks=False)
            retained = os.fstat(self._fd)
            if (not stat.S_ISDIR(named.st_mode)
                    or (named.st_dev, named.st_ino) != (retained.st_dev, retained.st_ino)):
                raise PrivateOutputError("private output rejected")
        except Exception:
            raise PrivateOutputError("private output rejected") from None
        return Path(self._path)

    def close(self):
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None

    def __enter__(self):
        self._check()
        return self

    def __exit__(self, *_exc):
        self.close()
