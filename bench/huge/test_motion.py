"""The control-only exporter must reproduce the full dependency graph."""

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
