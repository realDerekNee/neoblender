import unittest

from cold_score import validate


class FirstFrame(unittest.TestCase):
    def setUp(self):
        device = ["CPU", "AUTO"]
        pipeline = {
            "project_device": device,
            "configured": device,
            "requested": "project",
            "view": "Filmic",
            "look": "Medium",
            "passes": [0],
        }
        project = {"sha256": "project", "key": "spring"}
        self.snapshot = dict(**project, args={"tag": "source"}, stats={"strands": 100})
        self.post = dict(
            **project, args={"source": "timed", "compositor": "project"}, **pipeline
        )
        common = {
            "spp": 20,
            "seed": 17431,
            "width": 2164,
            "height": 1080,
            "device": "Metal",
        }
        self.timed = dict(
            **project,
            **common,
            lock="shared",
            args={"source": "source", "tag": "timed", "edits": None},
        )
        self.record = {
            "sha256": "project",
            "lock": "shared",
            "job": {"spp": 20, "scene": "spring", "count": 1},
            "render": dict(
                **common,
                metal_rt=True,
                replay=None,
                border=None,
                ms=[400],
                handoff_ms=[50],
                load_ms=1000,
                intervals=[[10, 10.5]],
            ),
            "post": dict(**pipeline, rows=[{"ms": 100}], first_ms=4000),
            "capture": {"seconds": 2, "stats": {"strands": 100}, "atlas": {"hits": 0}},
            "first_ms": 4000,
            "footprint": 1,
            "compiler_inclusive_upper": 2,
            "bvh_ms": 500,
        }

    def assess(self):
        return validate(self.record, "spring", self.snapshot, self.timed, self.post)

    def test_no_double_counting_bvh(self):
        self.assertEqual(self.assess()["other_ms"], 450)
        self.record["render"]["load_ms"] += 500
        with self.assertRaises(ValueError):
            self.assess()

    def test_overlap_charged_once(self):
        self.record["job"]["early"] = True
        self.record["capture"]["published_ms"] = 1600
        self.assertEqual(self.assess()["other_ms"], 850)
        self.record["capture"]["published_ms"] = 2001
        with self.assertRaises(ValueError):
            self.assess()

    def test_three_fences_and_no_instrumented_timing(self):
        self.record["job"].update(staged=True, early=True)
        self.record["render"]["staged"] = True
        capture = self.record["capture"]
        capture.update(published_ms=1600, layout_ms=900, geometry_ms=1150)
        self.assertEqual(self.assess()["other_ms"], 1550)
        for capture["geometry_ms"] in (800, 1650, float("nan")):
            with self.assertRaisesRegex(ValueError, "geometry published"):
                self.assess()
        capture["geometry_ms"] = 1150
        capture["manifest_ms"] = 1200
        with self.assertRaisesRegex(ValueError, "geometry published"):
            self.assess()
        capture["manifest_ms"] = 980
        for run in [self.timed, self.record["render"]]:
            run["timestamps"] = [[0, 0, 0, 0, "trace_shade", 1.25]]
            with self.assertRaises(ValueError):
                self.assess()
            run["timestamps"] = []

    def test_two_fences_overlap_without_free_time(self):
        self.record["job"].update(staged=True, early=True)
        self.record["render"]["staged"] = True
        self.record["capture"].update(published_ms=1600, layout_ms=900)
        self.assertEqual(self.assess()["export_ms"], 900)
        self.assertEqual(self.assess()["other_ms"], 1550)
        for layout in (0, 1700, 200):
            self.record["capture"]["layout_ms"] = layout
            with self.assertRaises(ValueError):
                self.assess()

    def test_parallel_launch_is_charged_from_the_same_clock(self):
        self.record["job"].update(staged=True, early=True, parallel_post=True)
        self.record["render"]["staged"] = True
        self.record["capture"].update(started_at=2.0, published_ms=1600, layout_ms=900)
        post = self.record["post"]
        post.update(capture_start=2.0, post_start=2.7, post_done=6.0, prep_ms=1234)
        self.assertEqual(self.assess()["other_ms"], 1550)
        for field, value in [
            ("capture_start", 1.0),
            ("post_start", 1.9),
            ("post_done", 5.5),
            ("prep_ms", 3400),
        ]:
            original = post[field]
            post[field] = value
            with self.assertRaisesRegex(ValueError, "parallel clocks"):
                self.assess()
            post[field] = original

    def test_reject_different_effective_controls(self):
        self.record["render"]["effective_controls"] = [[0, 0, 1, 1]]
        self.timed["effective_controls"] = [[0, 10, 1, 1]]
        with self.assertRaises(ValueError):
            self.assess()

    def test_reject_other_measurements(self):
        for target, key, value in [
            (self.record, "sha256", "another project"),
            (self.timed, "spp", 16),
            (self.timed["args"], "source", "old"),
            (self.post["args"], "source", "old"),
            (self.record["capture"]["atlas"], "hits", 1),
            (self.record["post"], "requested", "gpu"),
            (self.record["render"], "replay", "something"),
            (self.record, "compiler_inclusive_upper", 28 << 30),
            (self.record, "lock", "private"),
            (self.record, "first_ms", float("nan")),
        ]:
            with self.subTest(key=key):
                old = target[key]
                target[key] = value
                with self.assertRaises(ValueError):
                    self.assess()
                target[key] = old
