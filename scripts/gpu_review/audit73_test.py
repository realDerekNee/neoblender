"""Offline fixtures for audit73. No rendering, executables or hardware queue."""
from contextlib import nullcontext
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

import audit73 as audit


def exr():
    def attr(name, kind, value):
        return name + b"\0" + kind + b"\0" + struct.pack("<I", len(value)) + value

    channels = [b"Albedo.R", b"B", b"Depth.Z", b"Normal.Y"]
    names = b"".join(key + b"\0" + struct.pack("<4i", 2, 0, 1, 1) for key in channels) + b"\0"
    header = (struct.pack("<II", 20000630, 2) + attr(b"channels", b"chlist", names)
              + attr(b"compression", b"compression", b"\0")
              + attr(b"dataWindow", b"box2i", struct.pack("<4i", 0, 0, 32, 24)) + b"\0")
    data = np.zeros((25, 4, 33), dtype="<f4")
    data[12, :, 16] = [.75, 99., 3.95, -1.]
    first, stride = len(header) + 8*25, 8 + data[0].nbytes
    table = b"".join(struct.pack("<Q", first + i*stride) for i in range(25))
    return header + table + b"".join(struct.pack("<ii", i, stride-8) + row.tobytes()
                                      for i, row in enumerate(data))


class AuditTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        (self.root / "candidate/shaders").mkdir(parents=True)
        (self.root / "candidate/neoblender").write_bytes(
            b"NB_REVIEW_GUARD_MS NB_REVIEW_COMMANDS NB_REVIEW_DEVICE NB_REVIEW_LIMIT")
        (self.root / "candidate/shaders/metal_pt.metallib").write_bytes(b"test generic")
        (self.root / "hdr.nb").write_text('env("solid",hdri="synthetic.hdr")')
        (self.root / "synthetic.hdr").write_bytes(b"#?RADIANCE")
        Image.new("RGB", (1, 1)).save(self.root / "black.png")

    def fake(self, scene, fail=False, dump=True):
        out = self.root / scene
        out.mkdir()
        report = dict(rows={})
        args = SimpleNamespace(scene=scene, out=out, inputs=self.root, artifacts=self.root)
        seen = []
        self.seen = seen
        self.report = report

        def call(role, cmd, env):
            directory = Path(env["HOME"])
            seen.append(role)
            self.assertEqual(cmd[4], directory)
            self.assertEqual(env["NB_DEBUG"], "1")
            self.assertEqual(env["NB_REVIEW_GUARD_MS"], "100")
            self.assertTrue(all(env[k] == v for k, v in audit.PACED.items()))
            if scene != "hdr":
                self.assertTrue({"NB_AGX_ANALYTIC", "NB_ADAPTIVE", "NB_DUMP_AOV"}.isdisjoint(env))
            if fail:
                (out / f"{role}.log").write_text(json.dumps(dict(
                    schema="neoblender-cli-v1", ok=False, error=dict(message="GPU LightMix unavailable"))))
                raise ValueError("worker stopped")
            script, output, w, h, spp = audit.SPECS[scene]
            path = directory / output
            src = (directory / script).read_text()
            d = dict(width=w, height=h, requested_spp=spp, device="metal", denoiser="none")
            log = "NB_REVIEW_DEVICE rt=1 limit_ms=100 name=Apple GPU registry=123\n"
            if scene == "hidden":
                self.assertNotIn("--seed", cmd)
                self.assertEqual("ray_visibility" in src, role == "test")
                path.write_bytes(exr())
                d["compression"] = "none"
            else:
                image = Image.new("RGB", (w, h))
                if scene == "mask":
                    self.assertEqual("lamp=" in src, role == "test")
                    self.assertTrue((directory / "black.png").exists())
                else:
                    self.assertTrue((directory / "synthetic.hdr").exists())
                    self.assertEqual(int(env["NB_STILL_METALLIB"]), int(role == "test"))
                    self.assertEqual((env["NB_AGX_ANALYTIC"], env["NB_ADAPTIVE"]), ("1", "off"))
                    self.assertEqual(int(cmd[cmd.index("-s")+1]), 16)
                    prefix = Path(env["NB_DUMP_AOV"])
                    self.assertEqual(prefix.parent, out / role)
                    d["agx_profile"] = "analytic"
                    d["seed"] = int(cmd[cmd.index("--seed")+1])
                    if dump:
                        planes = np.full((3, h, w, 3), 99., dtype="<f4")
                        planes[0, :h//2] = 0.
                        planes[0, h//2:] = [2., 1., 3.] if role == "test" else [0., 2., 0.]
                        Path(str(prefix)+".aov").write_bytes(struct.pack("<II", w, h) + planes.tobytes())
                    if role == "test":
                        cache = directory / ".cache/neoblender"
                        cache.mkdir(parents=True)
                        (cache / "metal_pt_0.metallib").write_bytes(b"test generic")
                        log += "nb: source still base cause=settings\n"
                        image.putpixel((1, 2), (255, 0, 0))
                    else:
                        log += "hb: metal library 12.34 ms\n"
                image.save(path)
            artifact = dict(path=str(path), kind="lightmix" if scene == "hidden" else "pathtrace", details=d)
            log += json.dumps(dict(schema="neoblender-cli-v1", ok=True, artifacts=[artifact]))
            return log + "\nNB_REVIEW_COMMANDS count=2 peak_ms=2.450 submitted=2\n"

        ticket = SimpleNamespace(path=out, call=call)
        with patch.object(audit, "CheckedQueue") as queue, patch.object(audit, "check_space"), \
                patch.object(audit.os, "access", return_value=True):
            queue.return_value.take.return_value = nullcontext(ticket)
            audit.run(args, report)
            queue.return_value.take.assert_called_once()
        self.assertEqual(seen, ["test", "control"])
        return report

    def test_exr_center(self):
        result = self.fake("hidden")
        center = result["rows"]["test"]["center"]
        self.assertAlmostEqual(center["Depth.Z"], 3.95, places=5)
        self.assertEqual(center["Albedo.R"], .75)
        self.assertEqual(center["Normal.Y"], -1.)
        self.assertTrue(result["comparison"]["control_wall"])

    def test_black_alpha(self):
        result = self.fake("mask")
        self.assertTrue(result["comparison"]["test_black"])
        self.assertEqual(result["rows"]["test"]["mean_rgb8"], [0., 0., 0.])

    def test_hdr_cache_and_signed_delta(self):
        result = self.fake("hdr")["comparison"]
        self.assertTrue(result["precompiled_vs_runtime"])
        self.assertEqual((result["changed_pixels"], result["max_abs_rgb8"]), (1, 255))
        y = .2126 + .7152*.5 + .0722*1.5
        self.assertAlmostEqual(result["delta_mean_y"], y-.7152)
        for role, rgb, mean_y in (("test", [1., .5, 1.5], y), ("control", [0., 1., 0.], .7152)):
            aov = self.report["rows"][role]["aov"]
            self.assertEqual(aov["mean_rgb"], rgb)
            self.assertAlmostEqual(aov["mean_y"], mean_y)
            self.assertEqual(aov["bytes"], 8+320*200*36)
            self.assertEqual(aov["sha256"], audit.digest(self.root / "hdr" / role / aov["file"]))

    def test_no_dump_cannot_substitute_png_or_run_control(self):
        with self.assertRaisesRegex(ValueError, "missing or invalid HDR AOV"):
            self.fake("hdr", dump=False)
        self.assertEqual(self.seen, ["test"])
        self.assertNotIn("aov", self.report["rows"]["test"])
        self.assertNotIn("comparison", self.report)

    def test_invalid_aov(self):
        path = self.root / "bad.aov"
        valid = struct.pack("<II", 320, 200) + bytes(320*200*36)
        for name, raw in (("short", valid[:-1]), ("extra", valid+b"x"),
                          ("dimensions", struct.pack("<II", 200, 320)+valid[8:]),
                          ("nan", valid[:8]+struct.pack("<f", float("nan"))+valid[12:])):
            with self.subTest(name=name), self.assertRaises(ValueError):
                path.write_bytes(raw)
                audit.hdr_aov(path)

    def test_no_retry(self):
        with self.assertRaisesRegex(ValueError, "worker stopped"):
            self.fake("hidden", fail=True)
        self.assertEqual(self.seen, ["test"])
        self.assertEqual(self.report["rows"]["test"]["cli_error"]["message"], "GPU LightMix unavailable")


if __name__ == "__main__":
    unittest.main()
