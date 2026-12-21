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

    @unittest.skipUnless(sys.platform == "darwin", "POSIX shm on the Metal host")
    def test_denoised_plane_preserves_noisy_alpha_and_camera(self):
        import numpy as np
        from live_film import LiveFilm

        spec = dict(width=2, height=2, camera_passes=[0, 1, 1, 0])
        with film.allocate(None, 1, spec, clean=True) as fd:
            values = np.arange(12, dtype="<f4").reshape(2, 2, 3)
            with mmap.mmap(fd, 48) as buf:
                buf[:] = values.tobytes()
            worker = LiveFilm.__new__(LiveFilm)
            worker.w = worker.h = 2
            worker.clean = fd
            worker.clean_ao = None
            planes = {i: np.full((2, 2, 4), 0.5, np.float32) for i in (0, 3, 4, 6)}
            worker.combined(planes)
            np.testing.assert_array_equal(planes[0][:, :, :3], values[::-1])
            np.testing.assert_array_equal(planes[0][:, :, 3], 0.5)
            for i in (3, 4, 6):
                np.testing.assert_array_equal(planes[i], 0.5)
            worker.combined({6: planes[6]})

    @unittest.skipUnless(sys.platform == "darwin", "POSIX shm on the Metal host")
    def test_filtered_ao_uses_its_own_slot(self):
        import numpy as np
        from live_film import LiveFilm

        spec = dict(width=2, height=2, camera_passes=[0, 1, 1, 1])
        with film.allocate(None, 1, spec, clean=True) as color, film.allocate(None, 1, spec, clean=True) as ao:
            worker = LiveFilm.__new__(LiveFilm)
            worker.w = worker.h = 2
            worker.clean, worker.clean_ao = color, ao
            planes = {i: np.full((2, 2, 4), .25, np.float32) for i in (0, 2, 6)}
            for fd, value in ((color, .75), (ao, .5)):
                with mmap.mmap(fd, 48) as buf:
                    buf[:] = np.full((2, 2, 3), value, "<f4").tobytes()
            worker.combined(planes)
            np.testing.assert_array_equal(planes[0][:, :, :3], .75)
            np.testing.assert_array_equal(planes[2][:, :, :3], .5)
            np.testing.assert_array_equal(planes[2][:, :, 3], .25)
            np.testing.assert_array_equal(planes[6], .25)

    def test_uniform_film_rejects_missing_guides(self):
        from live_film import LiveFilm

        with self.assertRaisesRegex(ValueError, "uniform film requires"):
            LiveFilm(dict(width=2, height=2, source=".", count=1, uniform=True, denoise=True))

    def test_guides_need_a_filtered_target(self):
        from live_film import LiveFilm

        job = dict(width=2, height=2, source=".", count=1, guides=True)
        with self.assertRaisesRegex(ValueError, "guides require Metal OIDN"):
            LiveFilm(job)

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
