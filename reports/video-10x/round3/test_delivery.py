"""CPU-only regression tests for the movie validator and restart handling."""

import json
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch
import numpy as np

import deliver
from measure import frameset
from series import pairs, holdout


class FilmTests(TestCase):
    def test_spike_at_either_side_of_seam(self):
        y = np.arange(240).reshape(240, 1).astype("f")
        self.assertEqual(deliver.transition_frames(y), set())
        for i in (19, 20):
            x = y.copy()
            x[i] += 50
            self.assertEqual(deliver.transition_frames(x), {i})
        y[20:] -= 1
        self.assertEqual(deliver.transition_frames(y), {19, 20})

    def test_local_broken_tiles(self):
        v = np.zeros((10, 270, 480), dtype="uint8")
        v[6, 10:40, 10:40] = 80
        with patch("deliver.sp.check_output", return_value=v.tobytes()):
            self.assertEqual(deliver.spikes(Path("unused"), 10), {6: 900})

    def test_suites_and_grouping(self):
        for scene in ("monster", "duo", "classroom"):
            ids = frameset(scene)
            self.assertEqual(ids[:6], pairs)
            self.assertEqual(ids[6:], [] if scene == "classroom" else holdout)
            frames = [k for i in ids for k in (i, i + 1)]
            self.assertEqual(len(set(frames)), len(frames))
            self.assertEqual(len(frames), 12 if scene == "classroom" else 20)

    def test_cold_reject_resume_and_changed_inputs(self):
        calls = []

        def part(root, scene, start, length, first, count, spp, opts, content, trial):
            calls.append((start, first, trial))
            path = root / f"f{first:03}-{trial}.mp4"
            path.write_text(str(len(calls)))
            return dict(
                frame=first,
                count=count,
                file=path.name,
                content=content,
                sha256=deliver.sha(path),
                valid=True,
                message="",
                anchors=opts[""],
                reused=opts[""] if first or trial else 0,
                seconds=0,
                including_check=0,
                trace_ms=0,
                replay_gpu_ms=0,
                patch_ms=0,
                patch_pixels=0,
            )

        def join(root, rows):
            self.assertEqual([r["frame"] for r in rows], [0, 60, 120, 180])
            path = root / "movie.mp4"
            path.write_bytes(b"joined")
            return path

        with (
            TemporaryDirectory() as root,
            patch.object(deliver, "tmp", Path(root)),
            patch.object(deliver, "signature", return_value="unchanged") as signature,
            patch.object(deliver, "part", part),
            patch.object(deliver, "join", join),
            patch.object(deliver, "check", return_value=True),
            patch.object(deliver, "failed_frames", side_effect=[{119}, set(), set()]),
            redirect_stdout(StringIO()) as report,
        ):
            deliver.deliver("monster", "test", exercise=120)
            self.assertEqual(
                calls, [(0, 0, 0), (0, 60, 0), (0, 120, 0), (0, 120, 1), (0, 180, 0), (0, 60, 1)]
            )
            folder = Path(root) / "test"
            self.assertEqual(json.loads((folder / "result.json").read_text())["retries"], 2)
            (folder / "f180-0.mp4").write_text("damaged")
            deliver.deliver("monster", "test", exercise=120, resume=True)
            self.assertEqual(len(calls), 7)
            self.assertEqual(calls[-1], (0, 180, 1))
            signature.return_value = "different"
            with self.assertRaises(ValueError):
                deliver.deliver("monster", "test", exercise=120, resume=True)
            self.assertIn("simulated rejection", report.getvalue())


if __name__ == "__main__":
    main()
