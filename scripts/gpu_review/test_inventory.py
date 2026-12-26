import unittest
from pathlib import Path
from unittest.mock import patch

from inventory import HERE, SUITE, expected_inputs, inventory, read


class InventoryTests(unittest.TestCase):
    def test_no_archive_keeps_every_unmeasured_row(self):
        with patch("inventory.zipfile.ZipFile", side_effect=FileNotFoundError("absent")):
            rows = inventory(Path("."))
        self.assertEqual(len(rows), 10)
        self.assertEqual([r["scene"] for r in rows[:5]],
                         ["spring", "junk-shop", "classroom", "monster", "phone_dark"])
        self.assertTrue(all(r["status"] == "not_measured" and r["issues"] == ["absent"] for r in rows))
        self.assertEqual(sum(len(r["inputs"]) for r in rows), 82)

    def test_review_scope_is_independent_of_diagnostic_stills(self):
        scenes = read(HERE / "scenes.json")
        self.assertEqual(scenes["perfume_glass"]["res"], [1280, 720])
        self.assertEqual(scenes["perfume_glass"]["seeds"], [365, 2027, 7919])
        self.assertEqual(scenes["spring"]["frame"], 5)
        self.assertEqual(scenes["monster"]["res"], [1080, 1080])
        self.assertTrue(all(len(r["bounces"]) == 6 for r in scenes.values()))

    def test_wrong_junk_project_is_not_interchangeable(self):
        jobs = read(SUITE / "suite.json")["development"]
        junk = next(row for row in jobs if row["id"] == "junk-shop")
        with self.assertRaisesRegex(ValueError, "unregistered"):
            expected_inputs(junk, {junk["source"]: "different"})
