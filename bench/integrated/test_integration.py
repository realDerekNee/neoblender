"""Structural regressions that can break one pipeline without failing cargo check."""

import re
import unittest
from pathlib import Path

src = Path(__file__).resolve().parents[2] / "crates/neoblender-render/src"
metal = (src / "metal_pt.metal").read_text()
host = (src / "metal_pt.rs").read_text()


class Integration(unittest.TestCase):
    def test_specialization_ids(self):
        pairs = re.findall(r"constant (?:bool|uint) (FC_\w+) \[\[function_constant\((\d+)\)\]\]", metal)
        self.assertEqual(len({n for _, n in pairs}), len(pairs))
        self.assertEqual(
            {k: dict(pairs)[k] for k in ("FC_FIXED_LOBES", "FC_RECT_ENTRIES", "FC_MESH_VOLUME", "FC_TABLE")},
            {"FC_FIXED_LOBES": "9", "FC_RECT_ENTRIES": "10", "FC_MESH_VOLUME": "11", "FC_TABLE": "15"},
        )

    def test_distinct_repair_and_caustic_bits(self):
        self.assertIn("0x1_1000", host)
        self.assertIn("0x400 | 0x8000", host)
        self.assertIn("P.guide_mode & 0x10000u", metal)
        self.assertIn("P.guide_mode & 0x400u", metal)

    def test_params_replay_is_appended(self):
        params = metal.split("struct Params {", 1)[1].split("};", 1)[0]
        order = [
            "sample_group",
            "group_count",
            "precise_hit",
            "glass_guide",
            "liquid_offset",
            "fast_gi",
            "packed_refine",
            "replay_offset",
        ]
        offsets = [params.index(key) for key in order]
        self.assertEqual(offsets, sorted(offsets))
        self.assertIn("size_of::<Params>() == 624", host)
