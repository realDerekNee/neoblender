"""Guard the two boundaries and the relationship between a film and its wall time."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from playback import render_frame, validate_wall
from wall_take import pair


class WallTests(unittest.TestCase):
    def test_brackets_every_operation(self):
        events = []
        scene = SimpleNamespace(
            frame_current=6, frame_set=lambda n: events.append(("frame", n))
        )

        def clock():
            events.append("clock")
            return len(events) * 1000000

        def render():
            events.extend(["render", "composite", "restore"])
            return {"FINISHED"}

        live = SimpleNamespace(
            prepare=lambda s, f: events.append("send"),
            verify=lambda s, t: {"film_ready": 6100000, "delivered": 6400000},
        )
        with patch("playback.time.perf_counter_ns", side_effect=clock):
            stamps = render_frame(scene, render, 1, 6, live)
        self.assertEqual(
            events,
            [
                "clock",
                ("frame", 6),
                "clock",
                "send",
                "clock",
                "render",
                "composite",
                "restore",
                "clock",
            ],
        )
        self.assertEqual(
            validate_wall({"ms": [8], "frame_ms": 2, "wall_ns": stamps}, native=True), 8
        )
        with self.assertRaises(ValueError):
            validate_wall({"ms": [3], "frame_ms": 2, "wall_ns": stamps}, native=True)
        events.clear()
        with patch("playback.time.perf_counter_ns", side_effect=clock):
            render_frame(scene, render, 1, 6)
        self.assertEqual(
            events,
            [
                "clock",
                ("frame", 6),
                "clock",
                "clock",
                "render",
                "composite",
                "restore",
                "clock",
            ],
        )

    def test_aborted_render(self):
        scene = SimpleNamespace(frame_current=6, frame_set=lambda _: None)
        with self.assertRaises(ValueError):
            render_frame(scene, lambda: {"CANCELLED"}, 1, 6)

    def test_no_mixing_frames_or_shutter(self):
        def sample(n):
            return {
                "step": n,
                "seed": 4,
                "pose": [n],
                "ms": [5.0],
                "frame_ms": 1.0,
                "wall_ns": {
                    "start": 10,
                    "evaluated": 1000010,
                    "prepared": 1000011,
                    "film_ready": 3000000,
                    "delivered": 4000000,
                    "stop": 5000010,
                },
            }

        def session(name):
            return {
                "version": "A",
                "cpu_threads": ["AUTO", 18],
                "configured": ["CPU", "AUTO"],
                "transport": {"frame": 5},
                "job": {"backend": name},
                "rows": [sample(0), sample(1)],
            }

        c, n = session("cycles"), session("neo")
        self.assertEqual(pair(c, n)[0]["ratio"], 1)
        for key, value in (("pose", [42]), ("step", 0), ("seed", 55), ("ms", [1])):
            n = session("neo")
            n["rows"][1][key] = value
            with self.assertRaises(ValueError):
                pair(c, n)
        n = session("neo")
        n["configured"][0] = "GPU"
        with self.assertRaises(ValueError):
            pair(c, n)
