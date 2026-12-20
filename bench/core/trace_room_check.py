"""Replay the classroom gate without Blender, a GPU or any rendering dependencies."""

import csv
import json
import sys
from math import isclose, sqrt
from pathlib import Path


def verify(d):
    def rows(filename):
        with (d / filename).open() as table:
            return list(csv.DictReader(table))

    requested = {16319, 37447, 57163}
    actual = json.loads((d / "cpu/cycles/actual.json").read_text())
    assert len(actual) == 3
    for s in requested:
        rec = actual[f"classroom_{s}"]
        assert rec["settings"]["seed"] == rec["evaluated_seed"] == s and rec[
            "devices"
        ] == ["CPU"]
        assert (
            rec["settings"]["samples"] == 128
            and rec["settings"]["denoising_use_gpu"] is False
        )
    assert "InnocentVictim" in (d / "failure.log").read_text()
    assert len(rows("speed.csv")) == 2
    for entry in rows("speed.csv"):
        assert not entry["speed"] and int(entry["valid_metal_frames"]) == 0
        cells = [c for c in rows("cross.csv") if c["mode"] == entry["mode"]]
        assert len(cells) == 11
        assert {(int(c["seed"]), int(c["reference"])) for c in cells[:9]} == {
            (s, t) for s in requested for t in requested
        }
        for c in cells:
            b = 100 * (float(c["sum_x"]) / float(c["sum_y"]) - 1)
            e = 100 * sqrt(float(c["sq"]) / float(c["power"]))
            assert isclose(e, float(c["linear_pct"]), abs_tol=1e-9)
            assert isclose(b, float(c["energy_pct"]), abs_tol=1e-9)
            assert (abs(b) <= 2 and e <= 6) == (c["passed"] == "True")
        assert sum(c["passed"] == "True" for c in cells[:9]) == int(entry["cross"])
        assert (
            cells[-2]["seed"] == "first_pair"
            and cells[-2]["linear_pct"] == entry["linear"]
        )
        assert isclose(
            sum(
                float(entry[k])
                for k in (
                    "mean_error_share",
                    "neo_variance_share",
                    "cycles_variance_share",
                )
            ),
            1,
        )
        print(
            entry["mode"],
            entry["cross"] + "/9",
            round(float(entry["linear"]), 4),
            "%, untimed",
        )
    for name in ("crop", "unlit"):
        terms = {
            r["term"]: float(r["mean"])
            for r in rows("passes.csv")
            if r["scene"] == name
        }
        total = terms.pop("total")
        assert len(terms) == 8 and isclose(sum(terms.values()), total, rel_tol=1.0e-5)


if __name__ == "__main__":
    verify(Path(sys.argv[1] if len(sys.argv) > 1 else "."))
