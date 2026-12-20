import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from chart_stream import MAX_EARLY_PAGES, publish_prediction, read_plan


class TestPrediction(unittest.TestCase):
    def test_rejects_stale_or_oversized_predictions(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            for start, count in [(100, 1), (101, MAX_EARLY_PAGES+1)]:
                (p/"plan.ready").write_text(json.dumps(dict(start=start, pages=[{}]*count)))
                with self.assertRaises(ValueError):
                    read_plan(p, 101)

    def test_explicit_route_keeps_page_numbers(self):
        from chart_stream import validate_route, owner
        from pool import chart_threads
        from bench.first_frame.run import ChartWorkers
        group = ChartWorkers.__new__(ChartWorkers)
        group.route = [0, 1, 2, 2, 0, 3, 1]
        group.page_workers = 4
        widths = [96]*4+[160]*3
        self.assertEqual(chart_threads(4, 0), 3)
        validate_route(group.route, widths, 4)
        self.assertEqual([group.owner(i) for i in range(7)], group.route)
        self.assertEqual(owner(7, 4, group.route), 3)
        for route in ([], [4]*7, [1]*8, [0, 1, 2, -1, 0, 0, 0]):
            with self.assertRaises(ValueError):
                validate_route(route, widths, 4)

    def test_success_needs_matching_evaluated_inputs(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            guess = dict(page=0, rows=[["wood", "mix", 1, "Color"]])
            (p/"plan.ready").write_text(json.dumps(dict(start=77, pages=[guess])))
            item, = read_plan(p, 77)["pages"]
            src = p/"predicted0.tga"
            src.write_bytes(b"old")
            self.assertFalse(publish_prediction(p, item, dict(item, bump=["wood"])))
            self.assertFalse((p/"mip0.tga").exists())
            self.assertFalse(src.exists())
            src.write_bytes(b"new")
            self.assertTrue(publish_prediction(p, item, guess))
            self.assertEqual((p/"mip0.tga").read_bytes(), b"new")


class RetainedCharts(unittest.TestCase):
    def test_keep_is_per_page_exact_and_single_use(self):
        from chart_stream import ChartCache
        freed = []
        cache = ChartCache(lambda *args: freed.append(args))
        data = dict(page=2, rows=[["oak", "node", 0, "Color"]], bump=[])
        cache.put(data, ("first", 1))
        self.assertIsNone(cache.take(dict(data, page=0)))
        self.assertIsNone(cache.take(dict(data, bump=["oak"])))
        self.assertEqual(freed, [("first", 1)])
        cache.put(data, ("second", 2))
        self.assertEqual(cache.take(dict(data)), ("second", 2))
        self.assertIsNone(cache.take(data))
        cache.clear()
        self.assertEqual(len(freed), 1)

    def test_replaced_predictions_and_bounded_residency(self):
        from chart_stream import ChartCache
        freed = []
        cache = ChartCache(lambda *args: freed.append(args))
        cache.put(dict(page=0), ("predicted", 0))
        for page in range(6):
            cache.put(dict(page=page), ("confirmed", page))
        self.assertEqual(len(cache.held), 4)
        self.assertIn(("predicted", 0), freed)
        cache.clear()
        self.assertEqual(set(freed), {("predicted", 0)} | {("confirmed", p) for p in range(6)})
