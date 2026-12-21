"""Offline verification of the published R12 summaries. No renderer or Blender required."""

import csv
import json
import math
import statistics as stats
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCENES = {
    "phone_dark",
    "perfume_glass",
    "speaker_light",
    "classroom",
    "monster",
    "spring",
    "junk",
}


def read_rows(name):
    with (ROOT / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def same(value, expected):
    assert math.isclose(float(value), expected, abs_tol=1e-9, rel_tol=1e-10), (
        value,
        expected,
    )


def main():
    if not __debug__:
        raise RuntimeError("Run without Python optimization so the checks are enabled")
    builds = json.loads((ROOT / "builds.json").read_text())
    for program, hashes in builds["programs"].items():
        assert hashes["A"] == hashes["integrated"]
        assert (hashes["A"] != hashes["B"]) == (program == "production")
    freeze = json.loads((ROOT / "freeze.json").read_text())
    assert freeze["patch"] == builds["patch"] and not freeze["applied"]
    assert freeze["trees_unchanged_from"] == builds["base"]
    classroom = freeze["classroom_diagnostic"]
    assert not classroom["timing_eligible"]
    assert classroom["changed_pixels_raw"] == classroom["changed_pixels_png"] == 0
    leases = read_rows("leases.csv")
    assert len(set(r["scene"] for r in leases)) == len(leases)
    assert len(set(r["owner"] for r in leases)) == len(leases)
    previous = None
    good = set()
    for row in leases:
        assert row["scene"] in SCENES
        start = datetime.fromisoformat(row["take_Taipei"])
        end = datetime.fromisoformat(row["free_Taipei"])
        assert start <= end < datetime(2026, 12, 21, 8, 55)
        if start == end:
            assert row["status"] == "incomplete" and float(row["held_s"]) < 1
        assert previous is None or (start - previous).total_seconds() >= 30
        seconds = float(row["held_s"])
        assert 0 < seconds < 300 and abs((end - start).total_seconds() - seconds) <= 2
        previous = end
        if row["status"] == "measured":
            good.add((row["scene"], row["owner"]))
        else:
            assert row["status"] == "incomplete"

    results = read_rows("results.csv")
    pairs = read_rows("pairs.csv")
    stable = read_rows("stability.csv")
    assert {(p["scene"], p["owner"]) for p in pairs} == good
    assert {s["scene"] for s in results} == {s for s, _ in good}
    assert len(results) == len(good)
    for p, split in zip(pairs, stable, strict=True):
        for field in ("scene", "seed", "pair"):
            assert p[field] == split[field]
        for side in "AB":
            ms = json.loads(p["times_" + side])
            assert len(ms) == (3 if p["backend"] == "gpu_bench" else 2)
            assert min(ms) > 0
            same(p["warm_" + side], stats.median(ms))
            for field in ("digest_", "display_"):
                assert len(bytes.fromhex(p[field + side])) == 32
        same(p["delta_pp"], float(p["nrmse_pct_B"]) - float(p["nrmse_pct_A"]))
        same(p["delta_ms_pct"], (float(p["warm_B"]) / float(p["warm_A"]) - 1) * 100)
        assert int(p["width"]) * int(p["height"]) == int(p["n_pixels"])
        assert 0 <= int(p["gt_one"]) <= int(p["rgb_pixels"]) <= int(p["n_pixels"])
        assert (int(p["rgb_peak"]) == 0) == (int(p["rgb_pixels"]) == 0)
        if split["png_mae_delta"]:
            same(
                split["png_mae_delta"],
                float(split["png_mae_B"]) - float(split["png_mae_A"]),
            )
            assert sum(int(split["png_" + suffix]) for suffix in ("wins", "losses", "ties")) == int(
                p["rgb_pixels"]
            )
    for scene in results:
        group = [p for p in pairs if p["scene"] == scene["scene"]]
        assert len(group) == int(scene["pairs"])
        assert len({(p["seed"], p["pair"]) for p in group}) == len(group)
        for key in ("nrmse_pct_A", "nrmse_pct_B", "delta_pp", "rgb_mae", "mae"):
            same(scene[key], stats.mean(float(p[key]) for p in group))
        for key in ("rgb_pixels", "rgb_peak", "gt_one", "linear_pixels"):
            for fn in (min, max):
                same(scene[f"{key}_{fn.__name__}"], fn(int(p[key]) for p in group))
        for key in ("warm_A", "warm_B", "first_A", "first_B", "export_A", "export_B"):
            if scene[key]:
                same(scene[key], stats.median(float(p[key]) for p in group))
        same(scene["delta_pct"], (float(scene["warm_B"]) / float(scene["warm_A"]) - 1) * 100)
    print(f"Verified {len(leases)} leases, {len(results)} scenes and {len(pairs)} pairs.")


if __name__ == "__main__":
    main()
