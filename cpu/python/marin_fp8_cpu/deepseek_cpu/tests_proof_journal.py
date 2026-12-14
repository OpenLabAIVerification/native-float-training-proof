from pathlib import Path
import tempfile
import unittest
from .proof_journal import JournalError, PublicProofJournal, read_frames, scan_frames


class JournalTests(unittest.TestCase):
    def test_streamed_native_file_scan_caps_and_tampering(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"journal.bin";proof=Path(directory)/"public-stream.bin"
            data=b"public-synthetic-stream\x00"*((2<<20)//24+1)
            proof.write_bytes(data)
            with PublicProofJournal(path,create=True) as journal:
                with self.assertRaises(JournalError):journal.append_file("native-proof",{},proof,max_bytes=1)
                journal.append_file("native-proof",{"step":1},proof,max_bytes=4<<20)
            frames=list(scan_frames(path));self.assertEqual(len(frames),1)
            metadata,offset,length,_=frames[0]
            self.assertEqual(length,len(data));self.assertEqual(metadata["kind"],"native-proof")
            self.assertEqual(list(read_frames(path))[0][1],data)
            with path.open("r+b") as changed:
                changed.seek(offset+length-1);changed.write(b"!")
            with self.assertRaises(JournalError):list(scan_frames(path))
            with self.assertRaises(JournalError):PublicProofJournal(path)

    def test_replay_exact_payloads_order_and_seal(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "proofs.bin"
            with PublicProofJournal(path, create=True) as journal:
                journal.append("proof", {"ordinal": 0, "registration_digest": "ab" * 32}, b"real-proof-bytes-placeholder")
                journal.append("receipt", {"ordinal": 0}, b"exact-receipt")
                journal.seal()
                with self.assertRaises(JournalError):
                    journal.append("proof", {}, b"trailing")
            frames = list(read_frames(path, require_sealed=True))
            self.assertEqual([row[0]["kind"] for row in frames], ["proof", "receipt", "seal"])
            self.assertEqual(frames[0][1], b"real-proof-bytes-placeholder")

    def test_truncation_and_payload_tamper_refuse(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "proofs.bin"
            with PublicProofJournal(path, create=True) as journal:
                journal.append("proof", {"ordinal": 0}, b"payload-to-check")
            original = path.read_bytes()
            for data in (original[:-1], original[:-20], original[:11], original.replace(b"payload-to-check", b"payload-to-CHECK")):
                bad = Path(directory) / "bad.bin"
                bad.write_bytes(data)
                with self.assertRaises((JournalError, ValueError)):
                    list(read_frames(bad))

    def test_single_live_owner_and_restart_append(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "proofs.bin"
            first = PublicProofJournal(path, create=True)
            first.append("proof", {"ordinal": 0}, b"one")
            with self.assertRaises(JournalError):
                PublicProofJournal(path)
            first.close()
            with PublicProofJournal(path) as second:
                second.append("proof", {"ordinal": 1}, b"two")
            self.assertEqual([row[1] for row in read_frames(path)], [b"one", b"two"])
            with self.assertRaises(JournalError):
                list(read_frames(path, require_sealed=True))


if __name__ == "__main__":
    unittest.main()
