import json
import mmap
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import shared_film as film


class SharedFilmTests(unittest.TestCase):
    def test_fail_closed(self):
        for shape in [
            (0, 1, 1),
            (1, 1, 26),
            (2164, 1440, 25),
            (1, 1, 0),
            (8000, 8000, 1),
        ]:
            with self.assertRaises(ValueError):
                film.size(*shape)
        self.assertEqual(film.stride(1, 1), mmap.PAGESIZE)

    def test_extended_stride(self):
        self.assertEqual(film.stride(256, 2, 64), 32768)
        with self.assertRaises(ValueError):
            film.size(64, 64, 1, 0)

    @unittest.skipUnless(sys.platform == "darwin", "POSIX shm on the Metal host")
    def test_extended_live_slot(self):
        spec = dict(width=512, height=2, camera_passes=[0, 1, 1, 0])
        with film.allocate(None, 1, spec) as fd:
            with film.reader(fd, 512, 2, 1, 0, 64) as frame:
                self.assertEqual(len(frame), 512 * 2 * 64)
            with self.assertRaises(ValueError):
                film.reader(fd, 512, 2, 1, 0, 48)

    def test_full_take_budget(self):
        self.assertEqual(film.size(2164, 1080, 25), 25 * film.stride(2164, 1080))

    @unittest.skipUnless(sys.platform == "darwin", "POSIX shm on the Metal host")
    def test_mapped_frames_survive_child_exit(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "native.json").write_text(json.dumps({"width": 7, "height": 3}))
            with film.allocate(root, 3) as fd:
                program = (
                    "import mmap,sys; fd=int(sys.argv[1]); "
                    "m=mmap.mmap(fd,mmap.PAGESIZE*3); "
                    "m[::mmap.PAGESIZE]=b'abc'; m.close()"
                )
                subprocess.run(
                    [sys.executable, "-c", program, str(fd)], pass_fds=(fd,), check=True
                )
                for i in range(3):
                    with film.reader(fd, 7, 3, 3, i) as pixels:
                        self.assertEqual(len(pixels), 7 * 3 * 48)
                        self.assertEqual(pixels[0], b"abc"[i])
                        with self.assertRaises(TypeError):
                            pixels[1] = 0
                for count, i in [(3, -1), (3, 3), (2, 1)]:
                    with self.assertRaises(ValueError):
                        film.reader(fd, 7, 3, count, i)
            with self.assertRaises(OSError):
                os.fstat(fd)
