"""Small analytic checks and frozen-manifest tests. No rendering or driver work."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from trace_pair162 import plan as sweep
from trace_port161 import load, plan, pm
from trace_projects163 import plan as large
from trace_score161 import q, sampling
from trace_suite164 import compare

ROOT = Path(__file__).resolve().parents[4] / "neoblender-renderer/core"


class Invariants(unittest.TestCase):
    def test_native_controls_and_launch_receipts(self):
        from trace_projectcheck168 import check_control, check_launch

        d = ROOT / "round163"
        plan0 = load(d / "batch.json")
        check_control(d, plan0)
        f = d / "69061A"
        done = load(f / "done.json")
        t = d / done["ticket"]
        lease = load(t / "lease.json")

        def verify(p=plan0, receipt=lease, arm="A"):
            return check_launch(p, t, f, done, receipt, 0, 69061, arm)

        self.assertEqual(verify()[0], load(t / "build.json")["exe"])
        with self.assertRaises(AssertionError):
            verify(plan0 | {"spp": 8})
        with self.assertRaises(AssertionError):
            verify(arm="B")
        with self.assertRaises(AssertionError):
            verify(receipt=lease | {"end_ns": 1})
        with self.assertRaises(AssertionError):
            verify(receipt=lease | {"seconds": 601})
        with self.assertRaises(AssertionError):
            verify(plan0 | {"env": {"NB_MATERIAL_NODES": "0"}})

    def test_last_bucket(self):
        log = "nb: active 20/100 after 1\nnb: active 5/100 after 8\n"
        self.assertEqual(sampling(log, 100, 80, True), 100 + 20 * 7 + 5 * 72)
        self.assertEqual(sampling("adapt 0.000", 100, 384, False), 38400)
        with self.assertRaises(AssertionError):
            sampling(log + log, 100, 80, True)
        with self.assertRaises(AssertionError):
            sampling(log, 100, 4, True)

    def test_local_signal_survives(self):
        ref = np.ones((16, 16, 3))
        y = ref.copy()
        y[:8] += 0.02
        y[8:] -= 0.02
        r = q.score(y, ref)
        self.assertAlmostEqual(r["noise_pct"], 2.0)
        self.assertAlmostEqual(r["bias_pct"], 0.0)
        self.assertFalse(q.passes(r, q.score(ref, ref)))
        self.assertFalse(q.valid_energy(q.score(ref + 0.021, ref)))
        self.assertFalse(q.valid_energy(q.score(ref + [0.031, 0, 0], ref)))
        self.assertTrue(q.passes(q.score(ref + 0.01, ref), r))

    def test_all_seeds(self):
        ref = np.ones((8, 8, 3))
        a = {
            "scene": "synthetic",
            "cap": 80,
            "seed": 42,
            "head": "build",
            "owner": "batch",
            "tag": "both",
            "reference": "test",
            "linear": q.score(ref, ref),
            "row": {"warm_ms": 7},
            "clean": True,
        }
        b = a | {"seed": 365}
        c = a | {"tag": "cycles"}
        self.assertEqual(q.time_of([b, a], [42, 365], c), 7)
        for bad in [
            {"seed": 42},
            {"head": "different"},
            {"tag": "other"},
            {"owner": -1},
            {"clean": False},
            {"reference": "different"},
        ]:
            self.assertIsNone(q.time_of([a, b | bad], [42, 365], c))

    def test_same_ticket(self):
        with tempfile.TemporaryDirectory(dir=pm.work) as path:
            film = Path(path) / "temp.f32"
            np.ones((3, 3, 3), "<f4").tofile(film)
            a = {
                "owner": 1,
                "scene": "synthetic",
                "pair": 1,
                "seed": 42,
                "order": "BA",
                "cap": 4,
                "arm": "A",
                "trace": 2,
                "den": 1,
                "handoff": 1,
                "ms": 4,
                "file": str(film),
                "sha": pm.digest(film),
                "raw": "",
            }
            b = a | {"arm": "B", "ms": 3}
            (row,) = compare([b, a], (3, 3, 3))
            self.assertEqual(row["pct"], -25)
            for key in ["owner", "cap", "seed", "scene", "order"]:
                with self.assertRaises(AssertionError):
                    compare([a, b | {key: None}], (3, 3, 3))

    def test_original_binaries(self):
        x = plan(ROOT)
        self.assertEqual(x, load(ROOT / "round161/batch.json"))
        self.assertFalse(37447 in [s["seed"] for s in x["cycles"]["cases"].values()])
        for k in range(0, 6, 2):
            a, b = x["specs"][k : k + 2]
            self.assertEqual(a["flags"], b["flags"])
            self.assertNotEqual(a["program"], b["program"])
            self.assertEqual(a["source"], b["source"])

    def test_one_switch(self):
        p = sweep(ROOT)
        for a, b in p["blocks"]:
            arm = a["arm"]
            self.assertEqual(arm, 1 - b["arm"])
            self.assertEqual(a["scene"], b["scene"])
            self.assertEqual(a["job"]["seed"], b["job"]["seed"])
            self.assertEqual(a["job"]["spp"], b["job"]["spp"])
            fa = a.get("flags", a["job"].get("flags"))
            fb = b.get("flags", b["job"].get("flags"))
            self.assertEqual(
                {k for k in fa.keys() | fb.keys() if fa.get(k) != fb.get(k)},
                {"NB_CORE_SOBOL4", "NB_CORE_REFLECT_SUPPORT"},
            )
            if a["scene"] == "perfume_glass":
                for k, v in [("WALK", "4"), ("DETAIL", "1"), ("STRATA", "nested")]:
                    self.assertEqual(fa["NB_CORE_GLASS_" + k], v)
        for k in ("spring", "junk"):
            m = large(ROOT, k)
            self.assertEqual(m["h"], 1080)
            self.assertEqual(set(m["order"]), {"AB", "BA"})
            self.assertEqual(len(set(m["seeds"])), 3)
        with self.assertRaises(AssertionError):
            large(ROOT, "not-a-project")


if __name__ == "__main__":
    unittest.main(verbosity=2)
