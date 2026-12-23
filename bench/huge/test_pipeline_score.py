import unittest
from copy import deepcopy

from pipeline_score import compare, diagnostic


def log():
    return {
        "sha256": "project",
        "lock": "shared",
        "footprint": 8 << 30,
        "compiler_inclusive_upper": 10 << 30,
        "first_ms": 4200,
        "post": {
            "configured": ["CPU", "AUTO"],
            "project_device": ["CPU", "AUTO"],
            "requested": "project",
        },
        "capture": {
            "layout_ms": 1100,
            "geometry_ms": 1400,
            "published_ms": 1800,
            "atlas": {"hits": 0},
        },
        "job": {"staged": True},
        "render": {
            "spp": 9,
            "seed": 41,
            "replay": None,
            "device": "GPU",
            "effective_controls": [1],
            "pipeline_ready_ms": 1300,
            "bvh_ready_ms": 550,
            "load_ms": 1400,
            "setup_ms": 10,
            "geometry_wait_ms": 190,
            "texture_ms": 80,
            "archive": {
                "entries": ["trace_instanced", "order_paths"],
                "status": "empty",
                "bytes": 160,
                "key": "hash",
                "write_ms": 5,
                "total_ms": 1200,
                "fallback": False,
                "errors": [],
            },
        },
    }


class PipelineEvidence(unittest.TestCase):
    def test_empty_then_hit(self):
        first = log()
        other = deepcopy(first)
        arc = other["render"]["archive"]
        arc.update(status="hit", write_ms=0, total_ms=12)
        other["render"]["pipeline_ready_ms"] = 32
        self.assertEqual(
            [p["estimated_overlap_ms"] for p in compare(first, other)], [600, 12]
        )
        for patch in [
            {"status": "stale"},
            {"bytes": 0},
            {"fallback": True},
            {"key": "new"},
            {"entries": ["trace_instanced"]},
            {"write_ms": 1},
        ]:
            modified = deepcopy(other)
            modified["render"]["archive"].update(patch)
            with self.assertRaises(ValueError):
                compare(first, modified)

    def test_replay_is_separate(self):
        base = {"sha256": "same", "effective_controls": [1], "seed": 3}
        split = {
            **base,
            "spp": 9,
            "sample_group": 3,
            "ms": [11, 10],
            "trace_ms": [10, 9],
            "timestamps": [[1, 0, 0, 0, "trace_shade", 8], [1, 0, 0, 1, "film", 1]],
            "replay": None,
        }
        replay = {
            **base,
            "spp": 1,
            "replay": {"counts": [100], "stages": ["segments"], "ms": [[4, 1, 2]]},
        }
        d = diagnostic(split, replay)
        self.assertEqual(d["measured_gpu_ms"], 9)
        self.assertEqual(d["separate_replay_ms"]["segments"], 2)
        split["timestamps"].pop()
        with self.assertRaises(ValueError):
            diagnostic(split, replay)
