import gzip
import tempfile
import unittest
from pathlib import Path

from packed_streams import pack


class StreamPacking(unittest.TestCase):
    def test_verified_geometry_and_small_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            payload = b"ABCD" * 300000
            (root / "channels.bin").write_bytes(b"untouched")
            (root / "corners.bin").write_bytes(payload)
            pack(root, 100)
            self.assertEqual((root / "channels.bin").read_bytes(), b"untouched")
            self.assertEqual(gzip.decompress((root / "corners.bin.gz").read_bytes()), payload)
            self.assertFalse((root / "corners.bin").exists())

    def test_reject_stale_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for suffix in ("", ".gz"):
                (root / ("corners.bin" + suffix)).write_bytes(b"prior export")
            with self.assertRaises(FileExistsError):
                pack(root, 1)
            self.assertEqual((root / "corners.bin").read_bytes(), b"prior export")
