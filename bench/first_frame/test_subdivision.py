import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from subdivision import Reader, unpack


class SubdivisionTests(unittest.TestCase):
    def setUp(self):
        vertices = np.eye(3, dtype="f")
        ids = np.arange(3, dtype="i")
        self.blob = b"".join(a.tobytes() for a in [vertices, ids, vertices, ids, np.ones((3, 4), "f")])
        self.row = dict(lane=0, name="round", start=42, offset=0, end=len(self.blob), arrays=[3, 3, 3, None],
                        parts=[[0, 1]], slots=["paint"], colors={"gray": ["CORNER", 3]})
        self.obj = SimpleNamespace(name_full="round", material_slots=[
            SimpleNamespace(material=SimpleNamespace(name_full="paint"))])

    def test_reads_once_and_binds_colors_and_slots(self):
        with TemporaryDirectory() as d:
            p = Path(d)
            (p / "subdiv0.raw").write_bytes(self.blob)
            (p / "subdiv-1.ready").write_text(json.dumps(self.row))
            stats = {}
            reader = Reader(p, 42, stats)
            a = reader.get(self.obj)
            self.assertFalse(a.record[0].flags.writeable)
            self.assertIsNone(a.record[3])
            self.assertEqual(a.as_pointer(), -1)
            np.testing.assert_array_equal(a.record[4][0][1], [[0, 1, 2]])
            np.testing.assert_array_equal(a.color_attributes["gray"].data, np.ones((3, 4)))
            self.assertIs(reader.get(self.obj), a)
            self.assertEqual(stats["subdivision_draws"], 2)
            self.obj.material_slots.clear()
            with self.assertRaises(ValueError):
                reader.get(self.obj)

    def test_rejects_wrong_request_order_and_short_buffer(self):
        with TemporaryDirectory() as d:
            p = Path(d)
            (p / "subdiv0.raw").write_bytes(self.blob[:-1])
            for args in [dict(lane=1), dict(start=0), dict(offset=8), dict(name="square"), dict(end=1 << 31), {}]:
                (p / "subdiv-1.ready").write_text(json.dumps({**self.row, **args}))
                with self.assertRaises(ValueError):
                    Reader(p, 42, {}).get(self.obj)

    def test_two_lanes_validate_offsets_independently(self):
        with TemporaryDirectory() as d:
            p = Path(d)
            (p/"subdiv0.raw").write_bytes(2*self.blob)
            (p/"subdiv1.raw").write_bytes(self.blob)
            reader = Reader(p, 42, {}, count=2)
            for index, (lane, n) in enumerate([(0, 0), (0, 1), (1, 0)], 1):
                self.obj.name_full = str(index)
                row = dict(self.row, name=str(index), lane=lane, offset=n*len(self.blob), end=(n+1)*len(self.blob))
                (p/f"subdiv-{index}.ready").write_text(json.dumps(row))
                self.assertEqual(reader.get(self.obj).as_pointer(), -index)

    def test_corrupt_attribute_lengths(self):
        for changes in [dict(arrays=[3, 3, 2, None]), dict(colors={}), dict(parts=[]),
                        dict(colors={"gray": ["POINT", 4]}), dict(arrays=[3, 3, 3, 2])]:
            with self.assertRaises(ValueError):
                unpack({**self.row, **changes}, self.blob, 1)
