"""A restart must prove the source, producer, external files and every stream."""

import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from pipeline_score import compare, compare_files
from restart import restore, seal
from snapshot_cache import digest
from test_pipeline_score import log


class Restart(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.cache, self.out = root / "cache", root / "fresh"
        self.cache.mkdir()
        self.out.mkdir()
        self.source = root / "scene.blend"
        self.source.write_bytes(b"packed")
        self.asset = root / "attached.png"
        self.asset.write_bytes(b"attachment")
        self.paths = [str(self.asset)]
        self.job = {
            "scene": "test",
            "blend": str(self.source),
            "staged": True,
            "height": 20,
            "bulk_mesh": True,
        }
        for name in (
            "images.json",
            "controls.json",
            "points.bin",
            "corners.bin",
            "arcs.bin",
            "channels.bin",
            "roots.bin",
            "instances.bin",
            "node4.rgba",
            "attr5.rgba",
        ):
            (self.cache / name).write_bytes(name.encode())
        (self.cache / "native.json").write_text(
            json.dumps(
                {"frame": 77, "width": 30, "height": 20, "stats": {"instances": 3}}
            )
        )
        (self.cache / "0.film").write_bytes(b"do not reuse")
        (self.cache / "ready").touch()
        producer = patch("snapshot_cache.producer", return_value=["build"])
        self.producer = producer.start()
        self.addCleanup(producer.stop)
        seal(self.cache, self.job, digest(self.source), "blender", self.paths)
        self.job["reuse_from"] = str(self.cache)

    def load(self, frame=77, size=(30, 20)):
        return restore(self.job, self.out, "blender", self.paths, frame, size)

    def miss(self, **kwargs):
        self.assertIsNone(self.load(**kwargs))
        self.assertEqual(list(self.out.iterdir()), [])

    def test_only_validated_inputs_reused_across_different_samples(self):
        self.job.update(seed=12, spp=100)
        info = self.load()
        self.assertEqual(info["streams"], 11)
        self.assertEqual(info["textures"], 1)
        self.assertTrue((self.out / "points.bin").samefile(self.cache / "points.bin"))
        for name in ("0.film", "ready", "evaluated.json"):
            self.assertFalse((self.out / name).exists())

    def test_reject_project_frame_dimensions_or_exporter_change(self):
        self.miss(frame=78)
        self.miss(size=(31, 20))
        self.job["bulk_mesh"] = False
        self.miss()
        self.job["bulk_mesh"] = True
        self.producer.return_value = ["new"]
        self.miss()
        self.producer.return_value = ["build"]
        self.source.write_bytes(b"edited")
        self.miss()

    def test_edits_never_use_a_restart(self):
        for field in ("edits", "workers", "base"):
            self.job[field] = 1
            with self.assertRaises(ValueError):
                self.load()
            del self.job[field]

    def test_reject_same_length_stream_damage_or_external_change(self):
        for path in (self.asset, self.cache / "attr5.rgba", self.cache / "points.bin"):
            original = path.read_bytes()
            path.write_bytes(b"X" * len(original))
            self.miss()
            path.write_bytes(original)
        self.paths.clear()
        self.miss()

    def test_incomplete_cache_and_partial_link_failure_activate_full_export(self):
        with patch("restart.os.link", side_effect=OSError("cross-device")):
            self.miss()
        (self.cache / "delta.json").touch()
        self.miss()
        (self.cache / "evaluated.json").write_text("{")
        self.miss()

    def test_digest_matches_sha256_on_empty_and_binary_files(self):
        for data in (b"", b"abc", bytes(range(256)) * 9001):
            self.asset.write_bytes(data)
            self.assertEqual(digest(self.asset), hashlib.sha256(data).hexdigest())

    def test_restored_export_never_gets_cold_credit(self):
        first, warm = log(), log()
        warm["job"]["reuse_from"] = "base"
        warm["render"]["archive"].update(status="hit", write_ms=0)
        info = self.load()
        info["source"] = warm["sha256"]
        warm["capture"].update(restored=info, stats=info["stats"], atlas={"hits": 1})
        with self.assertRaises(ValueError):
            compare(first, warm)
        compare(first, warm, restored=True)
        info["source"] = "another project"
        with self.assertRaises(ValueError):
            compare(first, warm, restored=True)

    def test_pair_binds_restart_to_actual_export_and_exact_float_image(self):
        first, second = log(), log()
        first["job"]["seal"] = True
        first["seal_ms"] = 4.0
        second["job"]["reuse_from"] = str(self.cache.resolve())
        second["render"]["archive"].update(status="hit", write_ms=0)
        data = self.load()
        data["source"] = second["sha256"]
        second["capture"].update(restored=data, stats=data["stats"], atlas={"hits": 1})
        for pid, (path, row) in enumerate([(self.cache, first), (self.out, second)], 1):
            row["pid"] = pid
            (path / "0.rgb").write_bytes(b"linear")
            row["post"]["rows"] = [{"sha": digest(path / "0.rgb")}]
            (path / "signature").write_text("binary signature")
            (path / "result.json").write_text(json.dumps(row))

        def compare_pair():
            (self.out / "result.json").write_text(json.dumps(second))
            return compare_files(self.cache, self.out, restored=True)

        self.assertEqual(compare_pair()[0]["seal_ms"], 4)
        second["pid"] = first["pid"]
        with self.assertRaisesRegex(ValueError, "fresh process"):
            compare_pair()
        second["pid"] = 2
        (self.out / "0.rgb").write_bytes(b"edited")
        with self.assertRaisesRegex(ValueError, "damaged"):
            compare_pair()
        second["post"]["rows"][0]["sha"] = digest(self.out / "0.rgb")
        with self.assertRaisesRegex(ValueError, "differs"):
            compare_pair()
