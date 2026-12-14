"""Durable public frame journal. Replay bytes; never reconstruct PCS state."""
from __future__ import annotations

import hashlib
import fcntl
import os
from pathlib import Path
import struct

try:
    from .registration import canonical_bytes, strict_loads, require_hex
except ImportError:  # Standalone source-only tests in the isolated overlay.
    from registration import canonical_bytes, strict_loads, require_hex

MAGIC = b"DCPUJNL1"
MAX_METADATA = 1 << 20
MAX_PAYLOAD = 1 << 30
MAX_TRAINING_PAYLOAD = 1 << 41
MAX_FRAMES = 100000
DOMAIN = b"DEEPSEEK-CPU-PUBLIC-JOURNAL-v1\0"
KINDS = {"registration", "step-record", "proof", "native-proof", "training-proof", "abort", "receipt", "seal"}
COPY_CHUNK = 1 << 20


class JournalError(ValueError):
    pass


def read_frames(path, require_sealed=False):
    """Read ordinary frames; training streams require bounded scan_frames."""
    previous = bytes(32)
    sealed = False
    with Path(path).open("rb") as stream:
        if stream.read(8) != MAGIC:
            raise JournalError("journal magic")
        index = 0
        while True:
            header = stream.read(12)
            if not header:
                break
            if sealed or index >= MAX_FRAMES or len(header) != 12:
                raise JournalError("trailing, truncated or excessive journal frames")
            metadata_length, payload_length = struct.unpack("<IQ", header)
            if not 0 < metadata_length <= MAX_METADATA or payload_length > MAX_TRAINING_PAYLOAD:
                raise JournalError("journal frame size cap")
            metadata_bytes = stream.read(metadata_length)
            if len(metadata_bytes) != metadata_length:
                raise JournalError("truncated journal metadata")
            metadata = strict_loads(metadata_bytes)
            if type(metadata) is dict and metadata.get("kind") == "training-proof":
                raise JournalError("large training streams require bounded scan_frames, not read_frames")
            if payload_length > MAX_PAYLOAD:
                raise JournalError("ordinary journal frame size cap")
            payload = stream.read(payload_length)
            actual = stream.read(32)
            if len(metadata_bytes) != metadata_length or len(payload) != payload_length or len(actual) != 32:
                raise JournalError("truncated journal frame")
            if canonical_bytes(metadata) != metadata_bytes:
                raise JournalError("noncanonical journal metadata")
            if type(metadata) is not dict or set(metadata) != {"index", "kind", "context", "payload_sha256"}:
                raise JournalError("journal metadata schema")
            if type(metadata["index"]) is not int or metadata["index"] != index:
                raise JournalError("journal index/order")
            if metadata["kind"] not in KINDS:
                raise JournalError("journal frame kind")
            require_hex(metadata["payload_sha256"])
            if hashlib.sha256(payload).hexdigest() != metadata["payload_sha256"]:
                raise JournalError("journal payload digest")
            expected = hashlib.sha256(DOMAIN + previous + header + metadata_bytes + payload).digest()
            if actual != expected:
                raise JournalError("journal chain digest")
            if metadata["kind"] == "seal":
                if payload or metadata["context"] != {"frames_before_seal": index}:
                    raise JournalError("journal seal")
                sealed = True
            yield metadata, payload, actual.hex()
            previous = actual
            index += 1
    if require_sealed and not sealed:
        raise JournalError("journal is only an incomplete prefix")


def scan_frames(path, require_sealed=False):
    """Verify frames with bounded memory; return payload offsets, never bytes."""
    previous, sealed, index = bytes(32), False, 0
    with Path(path).open("rb") as stream:
        if stream.read(8) != MAGIC:
            raise JournalError("journal magic")
        while True:
            header = stream.read(12)
            if not header:
                break
            if sealed or index >= MAX_FRAMES or len(header) != 12:
                raise JournalError("trailing, truncated or excessive journal frames")
            metadata_length, payload_length = struct.unpack("<IQ", header)
            if not 0 < metadata_length <= MAX_METADATA or payload_length > MAX_TRAINING_PAYLOAD:
                raise JournalError("journal frame size cap")
            data = stream.read(metadata_length)
            if len(data) != metadata_length:
                raise JournalError("truncated journal metadata")
            metadata = strict_loads(data)
            if canonical_bytes(metadata) != data or type(metadata) is not dict or set(metadata) != {"index", "kind", "context", "payload_sha256"}:
                raise JournalError("journal canonical metadata/schema")
            if type(metadata["index"]) is not int or metadata["index"] != index or metadata["kind"] not in KINDS:
                raise JournalError("journal kind/index/order")
            if payload_length > (MAX_TRAINING_PAYLOAD if metadata["kind"] == "training-proof" else MAX_PAYLOAD):
                raise JournalError("journal kind payload size cap")
            require_hex(metadata["payload_sha256"])
            position = stream.tell()
            chain, payload_hash = hashlib.sha256(DOMAIN + previous + header + data), hashlib.sha256()
            remaining = payload_length
            while remaining:
                chunk = stream.read(min(COPY_CHUNK, remaining))
                if not chunk:
                    raise JournalError("truncated journal payload")
                chain.update(chunk); payload_hash.update(chunk); remaining -= len(chunk)
            actual = stream.read(32)
            if actual != chain.digest() or payload_hash.hexdigest() != metadata["payload_sha256"]:
                raise JournalError("journal payload/chain digest or truncation")
            if metadata["kind"] == "seal":
                if payload_length or metadata["context"] != {"frames_before_seal": index}:
                    raise JournalError("journal seal")
                sealed = True
            yield metadata, position, payload_length, actual.hex()
            previous, index = actual, index + 1
    if require_sealed and not sealed:
        raise JournalError("journal is only an incomplete prefix")


class PublicProofJournal:
    def __init__(self, path, *, create=False):
        self.path = Path(path)
        self.count = 0
        self.previous = bytes(32)
        self.sealed = False
        if create:
            self._lock_stream = self.path.open("x+b")
            fcntl.flock(self._lock_stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            self._lock_stream.write(MAGIC)
            self._lock_stream.flush()
            os.fsync(self._lock_stream.fileno())
            # Persist the directory entry before acknowledging any record.
            descriptor = os.open(self.path.parent, os.O_RDONLY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
        else:
            self._lock_stream = self.path.open("r+b")
            try:
                fcntl.flock(self._lock_stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                self._lock_stream.close()
                raise JournalError("journal already has a live owner") from None
        try:
            for metadata, _, _, digest in scan_frames(self.path):
                self.count += 1
                self.previous = bytes.fromhex(digest)
                self.sealed = metadata["kind"] == "seal"
        except BaseException:
            self._lock_stream.close()
            raise

    def append(self, kind, context, payload=b""):
        if self.sealed or self.count >= MAX_FRAMES:
            raise JournalError("sealed or full journal")
        if kind not in KINDS or type(payload) is not bytes:
            raise JournalError("journal kind/payload")
        if kind == "training-proof" or len(payload) > MAX_PAYLOAD:
            raise JournalError("journal payload cap")
        if kind == "seal" and (payload or context != {"frames_before_seal": self.count}):
            raise JournalError("journal seal context")
        metadata = {"index": self.count, "kind": kind, "context": context,
                    "payload_sha256": hashlib.sha256(payload).hexdigest()}
        data = canonical_bytes(metadata)
        if len(data) > MAX_METADATA:
            raise JournalError("journal metadata cap")
        header = struct.pack("<IQ", len(data), len(payload))
        digest = hashlib.sha256(DOMAIN + self.previous + header + data + payload).digest()
        # A failed/partial write is never silently truncated or retried. A new
        # constructor verifies the complete on-disk prefix before any append.
        self.sealed = True
        with self.path.open("ab") as stream:
            stream.write(header)
            stream.write(data)
            stream.write(payload)
            stream.write(digest)
            stream.flush()
            os.fsync(stream.fileno())
        self.count += 1
        self.previous = digest
        self.sealed = kind == "seal"
        return digest.hex()

    def append_file(self, kind, context, payload_path, *, max_bytes):
        """Append exact verified public stream bytes without a whole-file buffer.

        A changed source, partial write or I/O failure leaves the owner terminal
        and the on-disk attempt unaccepted. No truncation/retry is performed.
        """
        if self.sealed or self.count >= MAX_FRAMES or kind not in ("native-proof", "training-proof"):
            raise JournalError("native journal phase/kind/cap")
        limit = MAX_TRAINING_PAYLOAD if kind == "training-proof" else MAX_PAYLOAD
        if type(max_bytes) is not int or not 1 <= max_bytes <= limit:
            raise JournalError("native journal byte cap")
        import stat
        descriptor = os.open(payload_path, os.O_RDONLY | os.O_NONBLOCK)
        with os.fdopen(descriptor, "rb") as source:
            if not stat.S_ISREG(os.fstat(source.fileno()).st_mode):
                raise JournalError("proof journal source must be a regular file")
            size = os.fstat(source.fileno()).st_size
            if not 1 <= size <= max_bytes:
                raise JournalError("native stream payload size cap")
            first = hashlib.sha256()
            remaining = size
            while remaining:
                chunk = source.read(min(COPY_CHUNK, remaining))
                if not chunk:
                    raise JournalError("proof stream truncated during initial hash")
                first.update(chunk)
                remaining -= len(chunk)
            if source.read(1):
                raise JournalError("proof stream grew during initial hash")
            metadata = {"index": self.count, "kind": kind, "context": context, "payload_sha256": first.hexdigest()}
            data = canonical_bytes(metadata)
            if len(data) > MAX_METADATA:
                raise JournalError("native journal metadata cap")
            header = struct.pack("<IQ", len(data), size)
            chain, actual = hashlib.sha256(DOMAIN + self.previous + header + data), hashlib.sha256()
            source.seek(0)
            self.sealed = True
            with self.path.open("ab") as out:
                out.write(header); out.write(data)
                remaining = size
                while remaining:
                    chunk = source.read(min(COPY_CHUNK, remaining))
                    if not chunk:
                        raise JournalError("native stream changed/truncated during append")
                    out.write(chunk); chain.update(chunk); actual.update(chunk); remaining -= len(chunk)
                if source.read(1) or actual.digest() != first.digest():
                    raise JournalError("native stream changed during append")
                value = chain.digest()
                out.write(value); out.flush(); os.fsync(out.fileno())
        self.count += 1
        self.previous = value
        self.sealed = False
        return value.hex()

    def seal(self):
        return self.append("seal", {"frames_before_seal": self.count})

    def close(self):
        if hasattr(self, "_lock_stream") and not self._lock_stream.closed:
            self._lock_stream.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
