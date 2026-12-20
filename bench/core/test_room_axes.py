"""The size-only camera bridge can encode quarter turns, but not arbitrary rotations."""

import unittest

import numpy as np
from trace_room_axes import encode


class AreaRollTest(unittest.TestCase):
    def test_axes(self):
        rng = np.random.default_rng(71)
        for i in range(256):
            a = rng.normal(size=3)
            a = a / np.linalg.norm(a)
            t = np.cross(a, [0.0, 0.0, 1.0] if abs(a[2]) <= 0.999 else [0.0, 1.0, 0.0])
            t /= np.linalg.norm(t)
            b = np.cross(-a, t)
            if i % 2 == 0:
                t, b = b, t
            x = ((-1.0) ** (i // 2)) * t
            r = {
                "lights": [
                    {
                        "kind": {
                            "type": "area",
                            "position": [0, 0, 0],
                            "target": a.tolist(),
                            "size": [2, 3],
                        },
                        "id": "a",
                    }
                ],
                "profiles": [{"axis": x.tolist()}],
            }
            self.assertEqual(encode(r)[0]["swap"], i % 2 == 0)
            self.assertEqual(
                r["lights"][0]["kind"]["size"], [2, 3] if i % 2 else [3, 2]
            )
            self.assertFalse(encode(r)[0]["swap"])
            r["profiles"][0]["axis"] = ((t + b) / np.sqrt(2.0)).tolist()
            with self.assertRaises(ValueError):
                encode(r)


if __name__ == "__main__":
    unittest.main()
