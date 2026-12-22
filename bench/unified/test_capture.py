"""Fresh per-layer exports remain mandatory when the Cycles reference hits."""
from contextlib import nullcontext
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import engine
import plan
import reference_cache


class FreshCapture(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.queue = SimpleNamespace(take=lambda label: nullcontext(label))
        self.studio = dict(machine="fixture", version=plan.VERSION, blender="exe", oidn="lib", os="os", chip="chip")
        self.jobs = [job for job in plan.sequence()["development"] if job["backend"] == "instance"]

    def context(self, job):
        scratch = self.root / job["id"]
        scratch.mkdir()
        return engine.Frame(job, 0, self.root, scratch, self.queue, Path("unused"), self.root)

    @staticmethod
    def export(ticket, exe, tag, script, cfg, env, hook):
        folder = Path(cfg["out"])
        for name in ("native.json", "controls.json", "corners.bin"):
            (folder / name).touch(exist_ok=False)
        return {"restored": None}

    def test_cached_reference_triggers_new_source_and_override_captures(self):
        def hit(entry, ctx, registered, materialize):
            self.assertTrue(materialize)
            ctx.transport = dict(compositor=True, layers=[
                ("base", True, 0), ("disabled", False, 1), ("material override", True, 2)])

        self.assertTrue(self.jobs)
        for job in self.jobs:
            ctx = self.context(job)
            with self.subTest(job=job["id"]), patch.object(reference_cache.Entry, "load", hit), \
                    patch.object(engine, "blender", side_effect=self.export) as bg:
                ctx.reference(studio=self.studio, cache=self.root / "reference")
                self.assertEqual(list(ctx.layers), ["base", "material override"])
                self.assertEqual(bg.call_count, 2)
                for call, name in zip(bg.call_args_list, ctx.layers, strict=True):
                    _, _, tag, script, cfg, _, hook = call.args
                    self.assertEqual((tag, script, hook), ("capture", engine.HUGE / "instanced.py", "instance_entry.py"))
                    self.assertEqual(cfg["view_layer"], name)
                    self.assertEqual(cfg["blend"], str(ctx.source))
                    self.assertFalse(any(cfg[k] for k in ("base", "reuse_from", "incremental", "edits", "seal")))
                    self.assertEqual(cfg["out"], ctx.layers[name])
                self.assertEqual(len(set(ctx.layers.values())), 2)

    def test_refuse_linked_incremental_or_unverified_capture(self):
        ctx = self.context(self.jobs[0])
        ctx.transport = dict(compositor=False, layers=[("visible", True, 0)])
        for mode in ("restored", "unknown", "delta", "missing", "linked"):
            def stale(*args):
                receipt = self.export(*args)
                folder = Path(args[4]["out"])
                if mode == "restored":
                    return {"restored": {"textures": 1}}
                if mode == "unknown":
                    return {}
                if mode == "delta":
                    (folder / "delta.json").touch()
                if mode in ("missing", "linked"):
                    (folder / "native.json").unlink()
                if mode == "linked":
                    (folder / "native.json").symlink_to(folder / "controls.json")
                return receipt

            ctx.temp = self.root / mode
            ctx.temp.mkdir()
            with self.subTest(mode=mode), patch.object(engine, "blender", side_effect=stale):
                with self.assertRaisesRegex(ValueError, "fresh Neo|incomplete Neo"):
                    ctx.capture()
                self.assertFalse(ctx.layers)

    def test_never_overwrite_old_layer(self):
        ctx = self.context(self.jobs[0])
        ctx.transport = dict(compositor=False, layers=[("visible", True, 0)])
        layer = ctx.temp / "layer0"
        layer.mkdir()
        (layer / "attr0.rgba").write_bytes(b"old")
        with patch.object(engine, "blender") as bg, self.assertRaises(FileExistsError):
            ctx.capture()
        bg.assert_not_called()
        self.assertEqual((layer / "attr0.rgba").read_bytes(), b"old")
