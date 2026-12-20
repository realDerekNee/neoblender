import gzip
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from compact_film import compact


class FilmStream(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)

    def test_exact_bytes_and_atomic_rename(self):
        def render():
            subprocess.run([sys.executable, "-c",
                            "from pathlib import Path; p = Path('layer.part'); "
                            "p.write_bytes(bytes(range(256)) * 10000); p.rename('layer.nbf')"],
                           cwd=self.folder, check=True, timeout=20)
        compact(self.folder, render)
        path = self.folder / "layer.nbf.gz"
        self.assertEqual(list(self.folder.iterdir()), [path])
        self.assertEqual(gzip.decompress(path.read_bytes()), bytes(range(256))*10000)
        with self.assertRaises(FileExistsError):
            compact(self.folder, render)

    def test_no_writer_and_no_output(self):
        with self.assertRaisesRegex(OSError, "did not publish"):
            compact(self.folder, lambda: None)
        self.assertFalse((self.folder/"layer.nbf").exists())
        self.assertFalse((self.folder/"layer.part").exists())

    def test_failed_launch_does_not_leave_a_fifo_or_publish(self):
        def failure():
            raise RuntimeError("test")
        with self.assertRaisesRegex(RuntimeError, "test"):
            compact(self.folder, failure)
        self.assertFalse((self.folder/"layer.part").exists())
        self.assertFalse((self.folder/"layer.nbf.gz").exists())
