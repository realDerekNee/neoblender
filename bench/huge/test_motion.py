"""The control-only exporter must reproduce the full dependency graph."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from motion_score import verify_take
from transport import variant


class TakeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.full = Path(temp.name) / "full"
        self.fast = Path(temp.name) / "fast"
        for folder in (self.fast, self.full):
            folder.mkdir()
            rows = []
            for i, frame in enumerate([5, 6, 7, 8, 8]):
                rows.append(
                    {
                        "frame": frame,
                        "pose": {"camera": frame, "character": -frame},
                        "meshes": [9] if i == 4 else [],
                        "changed": 22 if i == 4 else 0,
                    }
                )
                (folder / f"{i}.json").write_text(json.dumps(rows[-1]))
            (folder / "4-9.bin").write_bytes(b"edited")
            (folder / "result.json").write_text(
                json.dumps({"controls": folder == self.fast, "rows": rows})
            )

    def test_skeletal_playback_rejects_rigid_or_reused_updates(self):
        for folder in (self.fast, self.full):
            rows = []
            for step in range(25):
                deformation = {k: step for k in "abc"}
                row = {
                    "frame": 5 + step,
                    "pose": {"camera": step, "character": step, "deform": deformation},
                    "moved": 18 if step else 0,
                    "meshes": [1] if step else [],
                }
                if step:
                    data = bytes([step])
                    (folder / f"{step}-1.bin").write_bytes(data)
                    row.update(
                        sha=hashlib.sha256(data).hexdigest(),
                        changed=8,
                        radial_delta=0.1,
                    )
                rows.append(row)
                (folder / f"{step}.json").write_text(json.dumps(row))
            (folder / "result.json").write_text(
                json.dumps(
                    {"rows": rows, "skeletal": True, "controls": folder == self.fast}
                )
            )
        self.assertEqual(len(verify_take(self.fast, self.full)), 49)
        for folder in (self.fast, self.full):
            (folder / "15-1.bin").write_bytes(bytes([14]))
        with self.assertRaisesRegex(ValueError, "unverified geometry"):
            verify_take(self.fast, self.full)
        for folder in (self.fast, self.full):
            (folder / "15-1.bin").write_bytes(bytes([15]))
            path = folder / "result.json"
            packet = json.loads(path.read_text())
            packet["rows"][12]["radial_delta"] = 0
            path.write_text(json.dumps(packet))
        with self.assertRaisesRegex(ValueError, "missing skeletal"):
            verify_take(self.fast, self.full)

    def test_each_independent_reference_matches_exactly_one_shard(self):
        from motion import HALVES, HIGH, SEEDS, clip_range

        for seed in (*SEEDS[1:], *HALVES, *HIGH):
            shards = {clip_range(seed, i) for i in range(1, 25)}
            for i in range(1, 25):
                self.assertEqual([s for s in shards if i in s], [clip_range(seed, i)])

    def test_pose_packet_and_mesh_must_match(self):
        self.assertEqual(len(verify_take(self.fast, self.full)), 6)
        for file in ["1.json", "4-9.bin"]:
            with self.subTest(file=file):
                target = self.fast / file
                target.write_bytes(b"stale")
                with self.assertRaises(ValueError):
                    verify_take(self.fast, self.full)
                target.write_bytes((self.full / file).read_bytes())

    def test_geometry_deltas_are_required_at_the_edit_only(self):
        fast = self.fast / "result.json"
        packet = json.loads(fast.read_text())
        packet["rows"][-1]["changed"] = 0
        fast.write_text(json.dumps(packet))
        with self.assertRaisesRegex(ValueError, "missing mesh"):
            verify_take(self.fast, self.full)
        packet["rows"][-1]["changed"] = 22
        packet["rows"][2]["meshes"] = [9]
        for folder, is_fast in [(self.fast, True), (self.full, False)]:
            (folder / "2-9.bin").write_bytes(b"wrong-frame")
            (folder / "result.json").write_text(
                json.dumps(dict(packet, controls=is_fast))
            )
        with self.assertRaisesRegex(ValueError, "missing mesh"):
            verify_take(self.fast, self.full)

    def test_repeated_still_is_not_animation(self):
        for folder in (self.fast, self.full):
            path = folder / "result.json"
            data = json.loads(path.read_text())
            data["rows"][1]["pose"]["camera"] = 5
            path.write_text(json.dumps(data))
        with self.assertRaises(ValueError):
            verify_take(self.fast, self.full)

    def test_motion_after_edit_is_not_a_control(self):
        for folder in (self.fast, self.full):
            path = folder / "result.json"
            data = json.loads(path.read_text())
            data["rows"][-1]["pose"]["character"] = -9
            path.write_text(json.dumps(data))
        with self.assertRaises(ValueError):
            verify_take(self.fast, self.full)


class MediumTests(unittest.TestCase):
    def test_absorption_and_scattering_pair_preserves_extinction(self):
        for mode, albedo in [("absorb", 0), ("scatter", 0.5)]:
            ops = [
                ["constant", 0, [], [[0] * 4]],
                ["noise", 2, [], []],
                ["constant", 0, [], [[3] * 4]],
            ]
            inputs = [0] * 28
            inputs[1], inputs[3] = 1, 2
            spec = {
                "materials": [
                    {
                        "name": "Smoke",
                        "node_graph": {"ops": ops, "leaves": [[13, 0, inputs]]},
                    }
                ]
            }
            variant(spec, {"probe": "medium", "roi": [0, 0, 50, 50]}, mode)
            self.assertEqual(ops[inputs[1]][3][0][:3], [albedo] * 3)
            self.assertEqual(ops[inputs[3]][:2], ["math", 12])
            self.assertEqual(ops[inputs[3] - 1], ["math", 4, [1, 2, 2], []])
            inputs[24] = 2
            inputs[3] = 2
            with self.assertRaises(ValueError):
                variant(spec, {"probe": "medium", "roi": [0, 0, 50, 50]}, mode)


class SessionTests(unittest.TestCase):
    def test_only_independent_uniform_halves_may_be_reused(self):
        from motion_score import HALVES, SEEDS, check_exposure, cohort

        self.assertEqual(cohort("b", "a", SEEDS[0]), "b")
        for seed in SEEDS[1:]:
            self.assertEqual(cohort("b", "a", seed), f"br{seed}")
        for seed in HALVES:
            self.assertEqual(cohort("b", "a", seed), f"ar{seed}")
            self.assertEqual(cohort("b", None, seed), f"br{seed}")
        with self.assertRaises(ValueError):
            cohort("b", "a", -1)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            digest = "af" * 32
            (path / "signature").write_text(digest)
            idle = {"untimed": True}
            check_exposure(path, HALVES[0], idle, idle, digest)
            for seed in SEEDS:
                for trace, post in [({}, idle), (idle, {})]:
                    with self.assertRaisesRegex(ValueError, "untimed"):
                        check_exposure(path, seed, trace, post, digest)
            with self.assertRaisesRegex(ValueError, "different renderer"):
                check_exposure(path, HALVES[1], {}, {}, "00" * 32)

    def test_timed_session_cannot_change_poses_or_use_untimed_references(self):
        from copy import deepcopy

        from motion_score import SEEDS, require_timed_session

        ref = {
            "lock": "fifo",
            "transport": {},
            "configured": "CPU",
            "project_device": "CPU",
            "persistent": True,
            "job": {
                "debug": False,
                "sha256": "project",
                "backend": "cycles",
                "queue": "default",
                "skeletal": True,
                "compositor": "project",
                "take": [0, 1],
            },
            "rows": [
                {
                    "step": i,
                    "seed": SEEDS[0],
                    "spp": 32,
                    "ms": [1.0],
                    "pose": {"deform": [i]},
                }
                for i in [0, 1]
            ],
        }
        timed = deepcopy(ref)
        timed["job"].update(queue="fixed", max_states=2097152, growth_percent=0)
        require_timed_session(ref, timed)
        for where, key, value in [
            ("", "persistent", False),
            ("", "untimed", True),
            ("", "lock", "other"),
            ("job", "queue", "default"),
            ("job", "pixels_only", True),
            ("job", "take", [1, 0]),
            ("job", "skeletal", False),
            ("job", "debug", True),
            ("job", "sha256", "different"),
            ("row", "ms", [float("nan")]),
            ("row", "spp", 16),
            ("row", "pose", {"deform": [0]}),
        ]:
            candidate = deepcopy(timed)
            target = (
                candidate["rows"][1]
                if where == "row"
                else candidate[where]
                if where
                else candidate
            )
            target[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                require_timed_session(ref, candidate)

    def test_coverage_paths_require_whole_cells_and_exact_counts(self):
        from motion_score import camera_budget

        frame = {
            "args": {"min_spp": 8},
            "minimum_spp": 8,
            "spp": 16,
            "width": 4,
            "height": 2,
            "sample_group": 4,
            "shared_filter": True,
            "border": None,
            "camera_samples": [64, 88, 128],
        }
        self.assertEqual(camera_budget(frame, 3)["mean"], [8, 11, 16])
        for changes in (
            {"camera_samples": [64, 85, 128]},
            {"camera_samples": [64, 88, 136]},
            {"camera_samples": None},
            {"minimum_spp": None},
            {"sample_group": 2},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                camera_budget({**frame, **changes}, 3)
