"""No live GPU required. Numerical equivalence uses Blender's NumPy build."""
import ctypes as ct
import json
from pathlib import Path
import platform
import tempfile
import unittest

import numpy as np

import bulk_mesh
from new_scene import read_open
from parallel_geometry import corners


class ChartRouting(unittest.TestCase):
    def test_page_widths(self):
        from resident import driver
        from argparse import ArgumentTypeError
        self.assertEqual(driver.preview_pages("128,192,96"), [128, 192, 96])
        for bad in ["", "0", "-1", "384", "96,128,", "192,NaN", ",".join(["96"] * 1025)]:
            with self.assertRaises(ArgumentTypeError):
                driver.preview_pages(bad)

    def test_distribution(self):
        from pool import chart_threads
        self.assertEqual(chart_threads(3, 6), 3)
        self.assertEqual(chart_threads(3, 4), 4)
        self.assertEqual(chart_threads(2, 0), 5)
        self.assertEqual(chart_threads(3, 0), 4)
        for bad in [(1, 6), (3, 11), (2, -1)]:
            with self.assertRaises(ValueError):
                chart_threads(*bad)

    def test_dedicated_worker_does_not_receive_hints_pages_or_upgrades(self):
        import io
        from types import SimpleNamespace
        from unittest.mock import Mock
        from bench.first_frame.run import ChartWorkers

        group = ChartWorkers.__new__(ChartWorkers)
        group.workers = [(SimpleNamespace(stdin=io.StringIO()), None) for _ in range(3)]
        group.events = [Mock() for _ in group.workers]
        group.page_workers = 2
        group.next_hint = group.next_page = 0
        group.pages = []
        group.upgrading = False
        group.events[0].receive.side_effect = [0, 2]
        group.events[1].receive.side_effect = [1]
        group.finish = Mock()
        for page in range(3):
            group.hint(json.dumps(dict(page=page, hint=True))+"\n")
        for page in range(3):
            group.submit(json.dumps(dict(page=page))+"\n")
        out = SimpleNamespace(stdin=io.StringIO())
        group.start_full()
        self.assertEqual(out.stdin.getvalue(), "")
        group.refine(out, 44)
        self.assertEqual(out.stdin.getvalue(), "0\n1\n2\n")
        group.events[-1].receive.assert_not_called()
        self.assertEqual(group.workers[-1][0].stdin.getvalue(), "")
        for slot, expected in [(0, [0, 2]*3), (1, [1]*3)]:
            sent = group.workers[slot][0].stdin.getvalue().splitlines()
            self.assertEqual([json.loads(x)["page"] for x in sent], expected)


class FirstOpen(unittest.TestCase):
    def test_material_append_rejects_remapping_or_missing_ids(self):
        from blender_host import load_materials
        from types import SimpleNamespace
        from contextlib import contextmanager

        factory = SimpleNamespace(name="Shared")
        for actual in ("Shared", "Shared.001", None):
            @contextmanager
            def load(path, link):
                self.assertFalse(link)
                dest = SimpleNamespace()
                yield SimpleNamespace(materials=["Shared"]), dest
                self.assertEqual(dest.materials, ["Shared"])
                dest.materials = [SimpleNamespace(name_full=actual) if actual else None]
            bpy = SimpleNamespace(data=SimpleNamespace(libraries=SimpleNamespace(load=load),
                                                       materials=[factory]))
            if actual == "Shared":
                self.assertEqual(load_materials(bpy, "input.blend"), 1)
                self.assertNotEqual(factory.name, "Shared")
            else:
                with self.assertRaises(ValueError):
                    load_materials(bpy, "input.blend")

    def test_forced_compile_schedule_is_stopped_before_launch(self):
        from types import SimpleNamespace
        from bench.first_frame.run import check_schedule

        args = SimpleNamespace(uncached_shaders=True, mode="fast", scene="monster",
                               height=360, spp=11, bounded_bands=True, group_bands=True, stream_mesh=True)
        with self.assertRaisesRegex(ValueError, "disabled R8"):
            check_schedule(args)
        for key, value in (("uncached_shaders", False), ("scene", "classroom"), ("mode", "live")):
            check_schedule(SimpleNamespace(**{**vars(args), key: value}))

    def test_grouped_commands_do_not_leak_between_modes(self):
        import os
        from types import SimpleNamespace
        from unittest.mock import patch
        from bench.first_frame.run import setup

        args = SimpleNamespace(still_only=True, shader_cache=None, pipeline_pack=None, group_bands=True,
                               fine_bands=False, bounded_bands=True, short_pacing=True, shared_upload=True,
                               local_edits=True)
        with patch.dict(os.environ, clear=True):
            with self.assertRaises(ValueError):
                setup(args)  # new_scene has no resident mode
            args.mode = "live"
            setup(args)
            self.assertEqual(os.environ["NB_FIRST_FRAME_GROUP_BANDS"], "1")
            self.assertEqual(os.environ["NB_FIRST_FRAME_RETAIN_BLAS"], "1")
            self.assertNotIn("NB_FIRST_FRAME_PREENCODE", os.environ)
            args.local_edits = args.bounded_bands = False
            with self.assertRaises(ValueError):
                setup(args)
            args.group_bands = False
            setup(args)
            self.assertNotIn("NB_FIRST_FRAME_GROUP_BANDS", os.environ)
            self.assertNotIn("NB_FIRST_FRAME_RETAIN_BLAS", os.environ)

    def test_early_build_is_opt_in_and_requires_a_fresh_shared_upload(self):
        from bench.first_frame.run import setup
        from types import SimpleNamespace
        from unittest.mock import patch
        import os

        args = SimpleNamespace(early_bvh=True, shared_upload=False, still_only=True,
                               shader_cache=None, pipeline_pack=None, short_pacing=True,
                               fine_bands=True, mode="fast")
        with patch.dict(os.environ, clear=True):
            with self.assertRaises(ValueError):
                setup(args)
            args.shared_upload = True
            args.mode = "live"
            with self.assertRaises(ValueError):
                setup(args)
            args.mode = "fast"
            setup(args)
            self.assertEqual(os.environ["NB_FIRST_FRAME_PREBUILD"], "1")
            self.assertEqual(os.environ["NB_CORE_BANDS"], "first-frame-fine")
            args.shared_upload = args.early_bvh = args.fine_bands = False
            setup(args)
            self.assertNotIn("NB_FIRST_FRAME_PREBUILD", os.environ)
            self.assertNotIn("NB_FIRST_FRAME_SHARED_UPLOAD", os.environ)
            self.assertEqual(os.environ["NB_CORE_BANDS"], "first-frame")
            args.bounded_bands = args.overlap_geometry = True
            setup(args)
            self.assertEqual(os.environ["NB_CORE_BANDS"], "first-frame-bounded")
            self.assertNotIn("NB_FIRST_FRAME_PREENCODE", os.environ)
            args.fine_bands = True
            with self.assertRaises(ValueError):
                setup(args)

    def opening(self, **extra):
        return "NB_OPEN " + json.dumps(dict(dict(sequence=1, start=100, opening=101, opened=105), **extra)) + "\n"

    def test_first_request_only(self):
        with tempfile.TemporaryDirectory(dir="target") as root:
            path = Path(root)/"log"
            path.write_text("Blender\n"+self.opening())
            self.assertEqual(read_open(path, 100)["opened"], 105)
            for text in ("", self.opening()*2, self.opening(sequence=2), self.opening(opening=99),
                         self.opening(opened=100), self.opening(start=98)):
                path.write_text(text)
                with self.assertRaises(ValueError):
                    read_open(path, 100)

    def test_barrier_records_all_open_time(self):
        with tempfile.TemporaryDirectory(dir="target") as root:
            path = Path(root)/"log"
            path.write_text(self.opening(staged=True, start=108))
            self.assertEqual(read_open(path, 108, True, 92)["opened"], 105)
            with self.assertRaises(ValueError):
                read_open(path, 108)
            with self.assertRaises(ValueError):
                read_open(path, 108, True, 102)
            path.write_text(self.opening(staged=True))
            with self.assertRaises(ValueError):
                read_open(path, 100, True, 92)


class Buffers(unittest.TestCase):
    def test_interleaved_and_inconsistent_data_are_not_borrowed(self):
        class Element:
            def __init__(self, address, value):
                self.value, self.address = value, address

            def as_pointer(self):
                return self.address

        storage = (ct.c_int32 * 8)(*range(8))
        elements = [Element(ct.addressof(storage)+4*i, i) for i in range(8)]
        buf = bulk_mesh.borrowed(elements, "value", 1, np.int32)
        self.assertFalse(buf.flags.writeable)
        self.assertEqual(list(buf.ravel()), list(range(8)))
        self.assertIsNone(bulk_mesh.borrowed(elements[::2], "value", 1, np.int32))
        elements[-1].value = 1
        self.assertIsNone(bulk_mesh.borrowed(elements, "value", 1, np.int32))


@unittest.skipUnless(platform.system() == "Darwin" and Path("target/release/libnbmesh.dylib").exists(),
                     "build the optional macOS mesh helper first")
class NativeMesh(unittest.TestCase):
    def test_batched_stream_and_interleaved_fallback(self):
        self.compare_mesh(bulk_mesh.Batch)

    def test_concurrent_spans_keep_slot_order_across_holes(self):
        from mesh_stream import Stream
        self.compare_mesh(Stream)

    def compare_mesh(self, cls):
        rng = np.random.default_rng(873)
        ref = []
        with tempfile.TemporaryFile(dir="target") as f:
            with cls(f, dict(write_ms=0), True) as batch:
                for n in (1, 3, 32, 81, 1023, 4095, 4096, 4097, 78563):
                    if n == 32:
                        ref.append(bytes(96))
                        f.write(ref[-1])
                    xyz = rng.normal(size=(n+2, 3)).astype(np.float32)
                    ids = rng.integers(len(xyz), size=n*3, dtype=np.int32)
                    norm = rng.normal(size=(n*3, 3)).astype(np.float32)
                    uv = rng.random((len(ids), 2), dtype=np.float32) if n%2 else None
                    ix = rng.integers(len(ids), size=(n, 3), dtype=np.int32)
                    record = xyz, ids, norm, uv, ix
                    for sign in (-1., 1.):
                        m = np.eye(4, dtype=np.float32)
                        m[0, 0], m[1, 1], m[2, 2] = sign*2, 0.5, 1.5
                        m[:3, :3] += rng.uniform(-0.125, 0.125, size=(3, 3)).astype(np.float32)
                        # Include the final partial SIMD tile for both arrays.
                        ids[-1], ix[-1, 0] = len(xyz)-1, len(ids)-1
                        m[:3, 3] = [3, 1, -2]
                        ref.append(corners(record, m).tobytes())
                        batch.submit(record, ix, m, np.linalg.inv(m[:3, :3]), sign < 0)
            f.seek(0)
            self.assertEqual(f.read(), b"".join(ref))

    def test_invalid_indices_and_nan_rejected(self):
        for vid, face, x in [(1, 0, 0), (0, -1, 0), (0, 0, np.nan)]:
            a = np.array([[x, 0, 1]], np.float32)
            record = (a, np.array([vid], np.int32), a, None)
            with tempfile.TemporaryFile(dir="target") as f, self.assertRaises(ValueError):
                with bulk_mesh.Batch(f, dict(write_ms=0)) as batch:
                    batch.submit(record, np.array([[face, 0, 0]], np.int32),
                                 np.eye(4, dtype=np.float32), np.eye(3, dtype=np.float32), False)


class PairedTimers(unittest.TestCase):
    @staticmethod
    def metadata(barrier):
        return dict(blender_pool=True, host_start=False, cache_hit=False, scene_resident=False,
                    archive=False, engine="cycles", barrier=barrier, seeds=[42], edits=[], runs=1,
                    height=360, request_ns=1000000, prepared_ns=990000, startup_ms=311.,
                    hosts=[dict(pid=8, sequence=1, staged=barrier,
                                start=4000000 if barrier else 1000000, opening=1100000, opened=3500000)],
                    file_to_png_ms=13., first_command_ms=10., button_ns=5000000, saved_ns=14000000,
                    button_to_png_ms=9., spp=4, denoise=True, pipeline_pack=False)

    def test_preserves_file_time_and_command_time(self):
        from compare_new import check_hosts
        for barrier in (False, True):
            row = self.metadata(barrier)
            self.assertEqual(check_hosts(row, "cycles", barrier), 10 if barrier else 13)
            for change in (dict(file_to_png_ms=10), dict(button_to_png_ms=7), dict(archive=True),
                           dict(cache_hit=True), dict(scene_resident=True), dict(startup_ms=0),
                           dict(variant=123), dict(denoise=False), dict(prepared_ns=2000000)):
                with self.assertRaises(ValueError):
                    check_hosts(dict(row, **change), "cycles", barrier)

    def test_native_edit_resolution_cannot_qualify_as_standard_film(self):
        from compare_new import check_hosts
        normal = self.metadata(False)
        small = dict(normal, height=180)
        self.assertEqual(check_hosts(small, "cycles", False, height=180), 13)
        with self.assertRaises(ValueError):
            check_hosts(small, "cycles", False)
        with self.assertRaises(ValueError):
            check_hosts(normal, "cycles", False, height=180)
        with self.assertRaises(ValueError):
            check_hosts(dict(normal, height=90), "cycles", False, height=90)

    def test_packed_path_must_confirm_a_hit(self):
        from compare_new import check_hosts
        row = self.metadata(False)
        row.update(engine="neo", chart_workers=1, still_only=True, direct=True, stream_charts=True,
                   pipeline_pack=True, first_stages=dict(bundle_hit=1), launch_to_png_ms=13.,
                   refinement=dict(file_to_full_ms=22.), hosts=row["hosts"]+[dict(row["hosts"][0],pid=9)])
        self.assertEqual(check_hosts(row, "neo", False), 13)
        for stages in ({},dict(archive_hit=1),dict(bundle_miss=1,bundle_hit=1),dict(bundle_hit=2)):
            with self.assertRaises(ValueError):
                check_hosts(dict(row, first_stages=stages), "neo", False)

    def test_material_read_charged_after_render_command(self):
        from compare_new import check_hosts
        for barrier in (False, True):
            row = self.metadata(barrier)
            main = row["hosts"][0]
            uv = dict(main, pid=9, staged=False, material_count=2, opening=4100000, opened=4300000)
            row.update(engine="neo", chart_workers=1, still_only=True, direct=True, stream_charts=True,
                       pipeline_pack=True, first_stages=dict(bundle_hit=1), launch_to_png_ms=10. if barrier else 13.,
                       refinement=dict(file_to_full_ms=22.), material_workers=True, hosts=[main, uv])
            self.assertEqual(check_hosts(row, "neo", barrier), 10 if barrier else 13)
            for change in (dict(staged=True), dict(material_count=0), dict(opening=main["start"]-1)):
                with self.assertRaises(ValueError):
                    check_hosts(dict(row, hosts=[main, dict(uv, **change)]), "neo", barrier)
            with self.assertRaises(ValueError):
                check_hosts(dict(row, material_workers=False), "neo", barrier)

    def test_shared_source_and_auxiliary_mesh_cannot_move_before_their_clocks(self):
        from compare_new import check_hosts
        for barrier in (False, True):
            row = self.metadata(barrier)
            main, = row["hosts"]
            first = main["start"] + 200000
            uv = dict(main, pid=9, opening=first, opened=first+10, staged=False, material_count=3)
            part = dict(uv, pid=10, material_count=0, mesh_count=9)
            expansion = dict(begin_ms=.01, inflate_ms=.05, ready_ms=.08)
            row.update(engine="neo", name="monster", hosts=[main, uv, part],
                       split_collection="BAT", material_workers=True, chart_workers=1,
                       overlap_geometry=True, direct=True, pipeline_pack=True, still_only=True,
                       stream_charts=True, first_stages=dict(bundle_hit=1), shared_input=expansion,
                       launch_to_png_ms=10. if barrier else 13., refinement=dict(file_to_full_ms=22.))
            self.assertEqual(check_hosts(row, "neo", barrier), 10 if barrier else 13)
            piped = dict(expansion, blocks=4, write_ms=.04, overlap_ms=.03)
            self.assertEqual(check_hosts(dict(row, shared_input=piped), "neo", barrier), 10 if barrier else 13)
            simultaneous = dict(row, parallel_open=True, stream_mesh=True,
                                shared_input=dict(piped, ready_ms=.15))
            if barrier:
                with self.assertRaises(ValueError):
                    check_hosts(simultaneous, "neo", barrier)
            else:
                self.assertEqual(check_hosts(simultaneous, "neo", barrier), 13.)
                for early in ([main, dict(uv, opening=main["opening"]), part],
                              [main, uv, dict(part, opening=main["opening"])]):
                    with self.assertRaises(ValueError):
                        check_hosts(dict(simultaneous, hosts=early), "neo", barrier)
            for change in (dict(overlap_ms=.041), dict(overlap_ms=.01), dict(blocks=0)):
                with self.assertRaises(ValueError):
                    check_hosts(dict(row, shared_input=dict(piped, **change)), "neo", barrier)
            for change in (dict(begin_ms=-.01), dict(ready_ms=.11), dict(inflate_ms=.1)):
                with self.assertRaises(ValueError):
                    check_hosts(dict(row, shared_input=dict(expansion, **change)), "neo", barrier)
            for change in (dict(staged=True), dict(pid=9), dict(mesh_count=0),
                           dict(material_count=3), dict(opening=main["start"]-1)):
                with self.assertRaises(ValueError):
                    check_hosts(dict(row, hosts=[main, uv, dict(part, **change)]), "neo", barrier)
            with self.assertRaises(ValueError):
                check_hosts(dict(row, overlap_geometry=False), "neo", barrier)
