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

    def fake(self, scene, fail=False):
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
                    d["seed"] = int(cmd[cmd.index("--seed")+1])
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

    def test_no_retry(self):
        with self.assertRaisesRegex(ValueError, "worker stopped"):
            self.fake("hidden", fail=True)
        self.assertEqual(self.seen, ["test"])
        self.assertEqual(self.report["rows"]["test"]["cli_error"]["message"], "GPU LightMix unavailable")


if __name__ == "__main__":
    unittest.main()
