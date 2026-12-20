import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import resident
import cache


class Session(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=Path("target"))
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.source = self.root / "demo.blend"
        self.source.write_text("demo")
        self.folder = self.root / "monster"
        self.folder.mkdir()
        self.request = {"name": "monster", "tag": "first"}
        for name, value in (("dependencies.json", "[]"), ("scene.json", '{"curves":0,"environment":{}}'),
                            ("geometry.bin", "data"), ("overlay.bin", ""), ("tiles0.tga", "data")):
            (self.folder / name).write_text(value)
        self.patches = [patch.dict(resident.driver.SCENES, monster=str(self.source.with_suffix(""))),
                        patch.object(resident.driver, "BLENDER", str(self.source)),
                        patch.object(resident.driver, "record")]
        for p in self.patches:
            p.start()
            self.addCleanup(p.stop)
        self.publish()

    def publish(self):
        self.assertTrue(cache.publish(self.folder, cache.inputs(self.source, self.source), 1,
                                      dict(height=360, atlas_side=4, tiles=1)))

    def test_invalid_keys(self):
        for k, v in (("seed", -1), ("name", "bad"), ("spp", 0), ("spp", 1.5), ("height", 0),
                     ("tag", "../x"), ("tag", "scene"), ("tag", "inputs"), ("tag", "dependencies")):
            with self.subTest(k=k, v=v), self.assertRaises(ValueError):
                resident.request(self.root, dict(self.request, **{k: v}))

    def test_reuse_then_replace(self):
        r = resident.Resident(self.root)
        sent = []
        r.send = sent.append
        r.wait = lambda prefix, lines: json.dumps({"device": "metal"})
        with patch.object(resident.subprocess, "Popen"):
            a = r.render(self.request)
            b = r.render(dict(self.request, tag="other", seed=978))
            (self.folder / "geometry.bin").write_text("new")
            self.publish()
            c = r.render(dict(self.request, tag="changed"))
        self.assertTrue(a["service_start"])
        self.assertTrue(a["cache_hit"])
        self.assertTrue(b["scene_resident"])
        self.assertFalse(c["scene_resident"])
        self.assertEqual((a["open_id"], b["open_id"], c["open_id"]), (1, 1, 2))
        self.assertEqual(sent[1], dict(op="render", seed=978, tag="other", spp=4))
        self.assertEqual(sent[2], dict(op="close"))


    def test_streamed_miss_retains_refined_scene(self):
        from unittest.mock import Mock

        (self.folder / "inputs.json").unlink()
        hosts = Mock()
        hosts.capture.return_value = (dict(tiles=1, atlas_side=4, capture_ms=24.),
                                      dict(file_to_png_ms=42., refinement={"file_to_full_ms": 80.}))
        r = resident.Resident(self.root, hosts)
        r.wait = Mock(return_value='{"device":"metal"}')
        sent = []
        r.send = sent.append
        with patch.object(resident.subprocess, "Popen"):
            a = r.render(self.request)
            b = r.render(dict(self.request, tag="reopen"))
        self.assertFalse(a["cache_hit"])
        self.assertEqual(a["file_to_png_ms"], 42.)
        self.assertEqual(a["refinement"]["file_to_full_ms"], 80.)
        self.assertTrue(b["scene_resident"])
        self.assertEqual(a["open_id"], b["open_id"])
        self.assertEqual(sent, [dict(op="render", seed=42, tag="reopen", spp=4)])
        hosts.capture.assert_called_once()

    def test_mutation_during_render(self):
        def wait(prefix, lines):
            if prefix == "RESULT ":
                self.source.write_text("different input")
            return "{}"

        r = resident.Resident(self.root)
        r.wait = wait
        with patch.object(resident.subprocess, "Popen"), self.assertRaisesRegex(RuntimeError, "changed"):
            r.render(self.request)
        resident.driver.record.assert_not_called()


class Streaming(unittest.TestCase):
    def test_failure_unblocks_waiting_chart_worker(self):
        import io
        import subprocess
        import sys
        from contextlib import ExitStack

        # Mimic a chart process waiting indefinitely for the HD pass.
        code = 'import sys; print("MIP 1", flush=True); sys.stdin.read()'
        with self.assertRaisesRegex(RuntimeError, "preview failed"):
            with ExitStack() as stack:
                proc = stack.enter_context(subprocess.Popen([sys.executable, "-c", code],
                                           stdout=subprocess.PIPE, stdin=subprocess.PIPE, text=True))
                events = resident.driver.Events(proc, io.StringIO())
                stack.callback(events.finish, proc)
                self.assertEqual(events.receive("MIP"), 1)
                raise RuntimeError("preview failed")
        self.assertEqual(proc.returncode, 0)
        self.assertFalse(events.thread.is_alive())

    def test_pool_jobs_do_not_consume_next_frame(self):
        import io
        from types import SimpleNamespace
        from pool import Job

        stream = io.StringIO("RESULT 1\nNB_HOST_DONE\nRESULT 2\nNB_HOST_DONE\n")
        sink = io.StringIO()
        proc = SimpleNamespace(stdout=stream, stdin=sink)
        for i in [1, 2]:
            with Job(proc, "input.blend", i, {}, True) as task:
                task.write("PREVIEW\n")
                task.close()
                task.close()
                self.assertEqual(list(task.stdout), [f"RESULT {i}\n"])
                self.assertEqual(task.wait(timeout=0), 0)
        self.assertEqual(sink.getvalue().count("END\n"), 2)

    def test_renderer_handoff_ends_at_result(self):
        import io
        from types import SimpleNamespace
        from pool import MetalJob

        stream = io.StringIO('PREVIEW {}\nRESULT {"frame":1}\nRESULT {"frame":2}\nREADY\n')
        sink = io.StringIO()
        proc = SimpleNamespace(stdout=stream, stdin=sink)
        with MetalJob(proc, {"tag": "first"}, 123) as task:
            task.write("geometry\n")
            task.close()
            self.assertEqual(list(task.stdout), ['PREVIEW {}\n', 'RESULT {"frame":1}\n'])
            self.assertEqual(task.wait(timeout=0), 0)
        first, second = sink.getvalue().splitlines()
        self.assertEqual(json.loads(first), dict(tag="first", keep_open=True, request_ns=123))
        self.assertEqual(second, 'geometry')
        self.assertEqual(stream.readline(), 'RESULT {"frame":2}\n')
