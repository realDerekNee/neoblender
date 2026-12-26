"""Synthetic ticket, film and command receipts. Never starts a real worker."""
from contextlib import contextmanager
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import lens72 as lens


DEVICE = "NB_REVIEW_DEVICE rt=1 limit_ms=100 name=Apple GPU registry=123\n"
COUNTS = "NB_REVIEW_COMMANDS count=2 peak_ms=4.5 submitted=2\n"
IO_ERROR = "nb: Metal animation trace failed (No such file or directory (os error 2))\n"


class Tests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        (self.root / "candidate").mkdir()
        for name in ("instanced", "neoblender"):
            (self.root / "candidate" / name).write_bytes(
                b"NB_REVIEW_GUARD_MS NB_REVIEW_DEVICE NB_REVIEW_COMMANDS NB_REVIEW_LIMIT")
        for name in (*lens.LENSES, "area", "weight"):
            (self.root / (name + ".nb")).write_text(name)
        self.seen, self.fail = [], False
        self.headers = {}

    def test_area_compares_last_trace_not_temporal(self):
        self.assertEqual(lens.stage_patch(self.root)["status"], "unavailable")
        for tag, n in (("pair", 2), ("single", 1)):
            root = self.root / tag / "stages"
            root.mkdir(parents=True)
            for i in range(n):
                for kind, v in [("trace", 80 if i == n - 1 else 10), ("temporal", n)]:
                    lens.Image.new("RGB", (80, 48), (v, 0, 0)).save(root / f"{i:04}-{kind}.png")
        info = lens.stage_patch(self.root)
        self.assertEqual(info["mean_rgb8"]["pair"], [80, 0, 0])
        self.assertEqual(info["difference"]["changed_pixels"], 0)

    @contextmanager
    def ticket(self, label):
        folder = self.root / label[7:] / "tickets" / label
        folder.mkdir(parents=True)

        def call(tag, args, env):
            args = list(map(str, args))
            self.assertEqual(env["NB_REVIEW_GUARD_MS"], "100")
            path = Path(env["HOME"])
            if tag.startswith("decode-"):
                np.full(self.headers[path], 20 if path.name.endswith("zoom") else 0, np.uint8).tofile(args[-1])
                return "Video: h264 (High), gbrp"
            self.seen.append(tag)
            if self.fail:
                raise ValueError("simulated device failure")
            if label.endswith("-instanced"):
                self.assertEqual(args[-4:], ["1", "73", "1", "shot"])
                (path / "shot-0.film").write_bytes(b"fixture")
                log = "RESULT " + json.dumps(dict(metal_rt=True, device="Apple GPU", width=8, height=8,
                                                  spp=1, seed=73)) + "\n"
            else:
                def value(key):
                    return args[args.index(key)+1]

                span = list(map(int, value("--mp4-range").split(":")))
                n = span[1]-span[0]+1
                w, h, spp = [int(value(key)) for key in ("-W", "-H", "-s")]
                self.headers[path] = (n, h, w, 3)
                Path(value("--mp4")).write_bytes(b"fixture")
                d = dict(width=w, height=h, requested_spp=spp, frames=n, frame_range=span,
                         gpu=True, single_frame_gpu_frames=0, cpu_frames=0, gpu_pipeline_slots=1,
                         sample_reuse_frames=0, static_reuse_frames=0, denoiser="none", timing=dict(trace_gpu_ms=2))
                if "--seed" in args:
                    d["seed"] = int(value("--seed"))
                log = ""
                if label.endswith("-dump"):
                    self.assertFalse(Path(env["NB_ANIM_SHUTTER_DUMP"]).parent.exists())
                    log = IO_ERROR
                    d["single_frame_gpu_frames"] = 1
                if label.endswith("-weight"):
                    linear = Path(env["NB_ANIM_SHUTTER_DUMP"])
                    raw = np.zeros((h, w, 4), "<f4")
                    raw[:, :, 3] = spp
                    raw[21:28, 27:34, 1], raw[21:28, 67:74, 1] = spp-1, 1
                    for prefix in ("a", "n", "c"):
                        raw.tofile(linear / (prefix + ".f32"))
                log += json.dumps(dict(schema="neoblender-cli-v1", ok=True,
                                       artifacts=[dict(kind="mp4", details=d)])) + "\n"
            text = DEVICE + log + COUNTS
            (folder / (tag + ".log")).write_text(text)
            return text

        yield SimpleNamespace(call=call, path=folder)
        lens.write(folder / "lease.json", dict(valid=True, device=False,
                                               files={p.name: lens.digest(p) for p in folder.iterdir()}))

    def simulate(self, name):
        args = SimpleNamespace(out=self.root / name, scene=name, inputs=self.root, artifacts=self.root)
        args.out.mkdir()
        report = dict(scene=name, comparison={}, rows={})
        with patch.object(lens, "CheckedQueue") as q, patch.object(lens, "check_space"), \
                patch.object(lens.os, "access", return_value=True), patch.object(lens.shutil, "which", return_value=__file__), \
                patch.dict(lens.os.environ, {"LENS72_CONTROL": str(self.root / "lens")}):
            q.return_value.take.side_effect = self.ticket
            lens.run(args, report)
            q.return_value.take.assert_called_once()
        lens.write(args.out / "result.json", report)
        return report

    def test_one_ticket_and_dump(self):
        r = self.simulate("lens")
        self.assertEqual(self.seen, ["1-hold", "1-step", "1-zoom", "4-hold", "4-step", "4-zoom"])
        self.assertEqual(r["comparison"]["4"]["step_vs_hold"]["changed_pixels"], 0)
        self.assertEqual(r["comparison"]["1"]["zoom_vs_hold"]["changed_pixels"], 96*64)
        d = self.simulate("dump")
        self.assertTrue(d["rows"]["1-dump"]["local_io_error"])
        self.assertEqual(d["comparison"]["vs_hold"]["changed_pixels"], 0)
        self.assertEqual(d["rows"]["1-dump"]["details"]["single_frame_gpu_frames"], 1)

    def test_cut_exposures_are_derived_from_the_registered_inputs(self):
        (self.root / "step.nb").write_text("0..1")
        (self.root / "follow-cut.nb").write_text("0..0.5")
        self.simulate("lens")
        mid = self.simulate("midcut")
        self.assertEqual((self.root / "midcut/1-midcut/midcut.nb").read_text(), "0..0.5")
        self.assertEqual(set(mid["comparison"]), {"one_zoom", "one_four", "four_zoom"})
        follow = self.simulate("follow-cut")
        self.assertEqual(set(follow["comparison"]), {"one_two", "one_four", "two_four"})

    def test_movie_visibility_controls_share_one_wall(self):
        (self.root / "shutter-hidden.nb").write_text('wall=box(1,1,1)|mat("emissive_cyan")\n'
            'cover=box(1,1,1)|mat("matte_white")\nray_visibility("cover",camera=false)\n')
        r = self.simulate("visibility")
        self.assertEqual(self.seen, ["wall","hidden","visible"])
        for tag in self.seen:
            args = r["rows"][tag]["argv"]
            self.assertEqual(args[args.index("--shutter")+1], "0.5")
            src = (self.root / "visibility" / tag / "visibility.nb").read_text()
            self.assertIn("emissive_cyan", src)
            self.assertEqual("cover=" in src, tag != "wall")
            self.assertEqual("ray_visibility(" in src, tag == "hidden")

    def test_mirror_success_flag_does_not_hide_warnings(self):
        ok = DEVICE + 'RESULT {"archive":{"fallback":false}}\n' + COUNTS
        lens.check_log(ok, False)
        lens.verify_device(ok)
        for log in (ok.replace("false", "true"), ok + "Metal fallback", ok + "NB_REVIEW_LIMIT"):
            with self.assertRaises(ValueError):
                lens.check_log(log, False)
            with self.assertRaises(ValueError):
                lens.verify_device(log)

    def test_dump_requires_matching_control(self):
        self.simulate("lens")
        (self.root / "lens/1-zoom/zoom.rgb").write_bytes(b"changed data")
        with self.assertRaisesRegex(ValueError, "RGB changed"):
            self.simulate("dump")
        self.assertNotIn("1-dump", self.seen)

    def test_weight_and_area(self):
        w = self.simulate("weight")
        self.assertEqual(self.seen, ["3spp", "2spp"])
        self.assertAlmostEqual(w["rows"]["3spp"]["linear"]["absolute_gap"], 1/3)
        self.assertEqual(w["rows"]["2spp"]["linear"]["absolute_gap"], 0)
        a = self.simulate("area")
        self.assertEqual(a["rows"]["pair"]["details"]["frame_range"], [0, 1])
        self.assertEqual(a["rows"]["single"]["details"]["frame_range"], [1, 1])
        self.assertEqual(a["comparison"]["patch"]["changed_pixels"], 0)

    def test_instanced(self):
        gen = self.root / "instanced72.py"
        gen.write_text("fixture")
        module = dict(CASES=[("one", 1, 0), ("limited", 2, 0), ("allowed", 2, 1)],
                      build=lambda path, *_: path.mkdir(),
                      check=lambda path: [float(path.name != "limited")] * 192)
        with patch.object(lens, "MIRROR", lens.digest(gen)), patch.object(lens.runpy, "run_path", return_value=module):
            c = self.simulate("instanced")["comparison"]
        self.assertTrue(c["white_controls"] and c["limited_black"])
        self.assertEqual(c["limited_vs_allowed"]["changed_pixels"], 64)

    def test_stop_on_failure(self):
        self.fail = True
        with self.assertRaisesRegex(ValueError, "simulated device failure"):
            self.simulate("lens")
        self.assertEqual(self.seen, ["1-hold"])
        for msg in ("NB_REVIEW_LIMIT", "nb: Metal animation trace failed (device lost)"):
            with self.assertRaises(ValueError):
                lens.check_log(IO_ERROR + msg, True)
        with self.assertRaises(ValueError):
            lens.check_log(IO_ERROR, False)


if __name__ == "__main__":
    unittest.main()
