import gzip
import hashlib
import json
import random
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
import unittest
import zlib

from blender_host import migrate_appended_lights
from chart_stream import instance_guess, publish_prediction
from collection_mesh import insert
from compare_new import check_geometry, check_settings
from new_scene import geometry_digest, static_digest
from shared_blend import expand_once
from timeline import critical_path, ledger


class FirstPng(unittest.TestCase):
    def test_critical_path_counts_acquisition_and_submissions_once(self):
        stages = dict(t_geometry=51, t_corners=60, t_wait=70, t_atlas=81, t_prepare=83, t_render=89,
                      t_encode=118, device_wall=27, dispatch_wall=15, trace_gpu=11, trace_span=14,
                      pace_sleep=2, pace_inside=1.5, nn_wall=5, nn_read=.5, nn_gpu=3, film=2, look=0,
                      png_encode=1.8, png_write=.2, build=11, command_count=12)
        row = dict(file_to_png_ms=185, first_command_ms=120, launch_to_png_ms=120, first_stages=stages,
                   fine_bands=True)
        capture = dict(geometry_ready_ms=50, result_ms=52, preview_join_ms=79, capture_ms=80,
                       stages=dict(graph_begin_ms=15, graph_eval_ms=21))
        for waited, shared, collector, renderer in ((70, 20, 10, 0), (80, 30, 0, 0), (80.75, 30, 0, .75)):
            stages["t_wait"] = waited
            split = critical_path(row, capture)
            self.assertEqual(sum(split.values()), row["first_command_ms"])
            self.assertEqual((split["overlap"], split["collector"], split["renderer"]),
                             (shared, collector, renderer))
            self.assertEqual((split["paced"], split["unpaced"], split["remaining"]), (1.5, 1.5, 17))
        with self.assertRaises(ValueError):
            critical_path(dict(row, fine_bands=False), capture)
        for value in (-1, 36, float("nan")):
            capture["stages"]["graph_eval_ms"] = value
            with self.assertRaises(ValueError):
                critical_path(row, capture)

    def test_geometry_submission_must_precede_the_measured_png(self):
        stages = dict(t_geometry=7, t_corners=8, t_submitted=9, t_wait=10, t_atlas=11, t_render=12,
                      prepack_hit=1, early_hit=1)
        row = dict(split_collection="part", hosts=[dict(mesh_count=3)], overlap_geometry=True,
                   bulk_mesh=True, early_bvh=True, first_stages=stages)
        part = dict(bulk_triangles=24, bulk_instances=3, ready_ms=6)
        capture = dict(geometry_ready_ms=7, collection=part, stages=dict(bulk_triangles=45), triangles=69)
        check_geometry(row, capture, 13)
        with self.assertRaises(ValueError):
            check_geometry(row, capture, 12)
        for change in (dict(ready_ms=8), dict(bulk_triangles=25), dict(bulk_instances=2)):
            with self.assertRaises(ValueError):
                check_geometry(row, dict(capture, collection=dict(part, **change)), 13)
        for change in (dict(prepack_hit=0), dict(t_submitted=11), dict(t_geometry=6), dict(early_hit=0)):
            with self.assertRaises(ValueError):
                check_geometry(dict(row, first_stages=dict(stages, **change)), capture, 13)

    def test_streamed_positions_require_a_real_mesh_and_joined_workers(self):
        stages = dict(t_positions=3, t_as_started=4, t_geometry=7, t_corners=8,
                      t_submitted=9, t_wait=10, t_atlas=11, t_render=12, prepack_hit=1, early_hit=1)
        row = dict(stream_mesh=True, static_mesh=True, split_collection="part", hosts=[dict(mesh_count=1)],
                   overlap_geometry=True, bulk_mesh=True, early_bvh=True, first_stages=stages)
        stats = dict(bulk_triangles=2, static_triangles=3, static_ready_ms=1, static_objects=1,
                     position_tasks=1, corner_tasks=1)
        capture = dict(geometry_ready_ms=7, triangles=9, stages=stats,
                       collection=dict(bulk_instances=1, bulk_triangles=4, ready_ms=5))
        check_geometry(row, capture, 13)
        for change in (dict(static_ready_ms=8), dict(static_triangles=2), dict(position_tasks=0)):
            with self.assertRaises(ValueError):
                check_geometry(row, dict(capture, stages=dict(stats, **change)), 13)
        with self.assertRaises(ValueError):
            check_geometry(dict(row, first_stages=dict(stages, t_as_started=9)), capture, 13)

    def test_append_matches_legacy_cycles_without_overwriting_explicit_settings(self):
        for version, explicit, initial, expected in [
                ((2, 93, 10), False, True, False),
                ((3, 5, 3), False, True, False),
                ((3, 5, 4), False, True, True),
                ((2, 93, 10), True, True, True),
                ((3, 6, 0), True, False, False)]:
            settings = SimpleNamespace(use_light_tree=initial, is_property_set=lambda key: explicit)
            migrate_appended_lights(settings, version)
            self.assertIs(settings.use_light_tree, expected)

    def test_scene_settings_come_from_the_paired_render(self):
        limits = dict(bounces=[6, 6, 18], transparent_bounces=12, volume_bounces=0,
                      caustics=[True, True], clamp=[0, 10], blur=1, width=1.5, source_filter="GAUSSIAN")
        scene = dict(bounces=18, limits=dict(limits, ao_distance=0.), cycles=dict(use_light_tree=False))
        baseline = dict(bounces=18, limits=limits, use_light_tree=False)
        check_settings(scene, baseline)
        with self.assertRaises(ValueError):
            check_settings(dict(scene, cycles={}), baseline)
        for change in (dict(bounces=8), dict(limits={}), dict(limits=dict(limits, transparent_bounces=8)),
                       dict(use_light_tree=True), dict(use_light_tree=None)):
            with self.assertRaises(ValueError):
                check_settings(scene, dict(baseline, **change))

    def test_instance_hint_cannot_override_actual_bin_order(self):
        self.assertEqual(sorted(instance_guess(i) for i in range(1, 8)), [i/8 for i in range(1, 8)])
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            prediction = dict(page=4, rows=[["oak", "Mix", 6, "Overlay/0.25"]])
            truth = dict(page=4, rows=[["oak", "Mix", 6, "Overlay/0.75"]])
            (folder / "predicted4.tga").write_bytes(b"wrong")
            self.assertFalse(publish_prediction(folder, prediction, truth))
            self.assertFalse(list(folder.iterdir()))

    def test_one_clock_including_png_and_overlapping_bvh(self):
        s = dict(t_geometry=51, t_corners=60, t_wait=70, t_atlas=81, t_prepare=83, t_render=89,
                 t_encode=118, device_wall=27, dispatch_wall=15, trace_gpu=11, trace_span=14,
                 pace_sleep=2, nn_wall=5, nn_read=.5, nn_gpu=3, film=2, look=0, png_encode=1.8,
                 png_write=.2, build=11, command_count=12)
        row = dict(file_to_png_ms=185, first_command_ms=120, launch_to_png_ms=120, first_stages=s)
        capture = dict(geometry_ready_ms=50, result_ms=52, preview_join_ms=79, capture_ms=80)
        trial = ledger(row, capture)
        self.assertEqual(trial["renderer_wait"], 10)
        self.assertEqual(trial["phases"]["atlas_ipc"], 1)
        self.assertEqual(sum(trial["phases"].values()), 40)
        serial = dict(row, fine_bands=True, first_stages=dict(s, pace_inside=1.5))
        parts = ledger(serial, capture)["phases"]
        self.assertEqual(parts["between_commands"], 1.5)
        self.assertEqual(parts["dispatch_edges"], .5)
        self.assertEqual(sum(parts.values()), 40)
        serial["first_stages"]["pace_inside"] = 3
        with self.assertRaises(ValueError):
            ledger(serial, capture)
        s["t_wait"] = 80.75
        trial = ledger(row, capture)
        self.assertEqual(trial["renderer_wait"], 0)
        self.assertEqual(trial["phases"]["geometry_remainder"], .75)
        self.assertEqual(trial["phases"]["atlas_ipc"], .25)
        s["t_wait"] = 82
        with self.assertRaises(ValueError):
            ledger(row, capture)
        s["t_wait"] = 70
        with self.assertRaises(ValueError):
            ledger(dict(row, first_command_ms=118), capture)
        with self.assertRaises(ValueError):
            ledger(dict(row, first_stages=dict(s, trace_gpu=16)), capture)

    def test_only_one_complete_request_local_source(self):
        with TemporaryDirectory() as tmp:
            src, dst = [Path(tmp)/p for p in ("input", "expanded")]
            raw = b"BLENDER-v400" + bytes(4096)
            good = gzip.compress(raw)
            for invalid in [b"BLENDER", gzip.compress(b"x"*32), good[:-2], good+good,
                            good[:12]+bytes(7)+good[19:]]:
                src.write_bytes(invalid)
                with self.assertRaises((ValueError, zlib.error)):
                    expand_once(src, dst, time.time_ns())
                self.assertFalse(dst.exists())
            src.write_bytes(good)
            self.assertEqual(expand_once(src, dst, time.time_ns())["bytes"], len(raw))
            self.assertEqual(dst.read_bytes(), raw)
            with self.assertRaises(FileExistsError):
                expand_once(src, dst, time.time_ns())

    def test_parallel_source_validates_large_expansions_and_never_publishes_bad_input(self):
        with TemporaryDirectory() as tmp:
            src, dest = [Path(tmp)/name for name in ("input", "expanded")]
            # Exercise both output-limited and input-limited blocks.
            raw = b"BLENDER-v400" + bytes(9 << 20) + random.Random(7).randbytes(2 << 20)
            good = gzip.compress(raw, compresslevel=1)
            for invalid in (good[:-8]+bytes(4)+good[-4:], good+good,
                            good[:-4]+(len(raw)-1).to_bytes(4, "little")):
                src.write_bytes(invalid)
                with self.assertRaises((ValueError, zlib.error)):
                    expand_once(src, dest, time.time_ns())
                self.assertEqual(list(Path(tmp).iterdir()), [src])
            src.write_bytes(good)
            result = expand_once(src, dest, time.time_ns())
            self.assertGreater(result["blocks"], 3)
            self.assertEqual(dest.read_bytes(), raw)
            self.assertLessEqual(result["overlap_ms"], min(result["write_ms"], result["inflate_ms"]))

    def test_logical_splice_hash_and_truncation(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            a, b, c = [bytes([i])*96 for i in (1, 2, 3)]
            (folder/"geometry.bin").write_bytes(a+c)
            (folder/"collection.raw").write_bytes(b)
            for i, full in enumerate((b+a+c, a+b+c, a+c+b)):
                self.assertEqual(geometry_digest(folder, i, 1), hashlib.sha256(full).hexdigest())
            for span in [(3, 1), (0, 2), (-1, 1)]:
                with self.assertRaises(ValueError):
                    geometry_digest(folder, *span)

    def test_static_ranges_interleave_with_collection_and_main_in_draw_order(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            a, b, c, d, e = [bytes([i])*96 for i in range(5)]
            (folder/"geometry.bin").write_bytes(a+e)
            (folder/"collection.raw").write_bytes(c)
            (folder/"static.raw").write_bytes(d+b)
            spec = dict(triangles=5, blocks=[["mat", 1]]*5,
                        collection_range=[2, 1], static_blocks=[[1, 1, 1], [3, 0, 1]])
            self.assertEqual(static_digest(folder, spec), hashlib.sha256(a+b+c+d+e).hexdigest())
            with self.assertRaises(ValueError):
                static_digest(folder, dict(spec, static_blocks=spec["static_blocks"]*2))
            (folder/"static.raw").write_bytes((d+b)[:-1])
            with self.assertRaises(ValueError):
                static_digest(folder, spec)

    def test_stale_material_order_and_short_stream_fail_closed(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            a = SimpleNamespace(name_full="paint")
            item = SimpleNamespace(name_full="ball", material_slots=[SimpleNamespace(material=a)])
            row = dict(start=10, parts=[["ball", "paint", 23]])
            (folder/"collection.json").write_text(json.dumps(row))
            blocks = [["paint", 0]]

            def read(stamp=10):
                return insert(folder, stamp, [item], blocks, {})

            (folder/"collection.raw").write_bytes(bytes(23*96))
            self.assertEqual(read(), 23)
            self.assertEqual(blocks, [["paint", 23]])
            blocks[0][1] = 0
            with self.assertRaises(ValueError):
                read(11)
            a.name_full = "changed"
            with self.assertRaises(ValueError):
                read()
            a.name_full = "paint"
            (folder/"collection.raw").write_bytes(bytes(21*96))
            with self.assertRaises(ValueError):
                read()
