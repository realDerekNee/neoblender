"""Bind the review edition to the approved development settings, without reading anonymous pixels."""

from session8 import base
from packet8 import freeze, native
from search8 import prepare
import json, csv, sys


def set_up(proof):
    settings = {"phone": "pilot-4096-96", "stage": "pilot-48-0"}
    old = json.loads((base / "pilot/freeze.json").read_text())
    presets = {"perfume": old["perfume"]}
    with (proof / "tiers.csv").open() as f:
        tiers = list(csv.DictReader(f))
    for n, label in settings.items():
        eligible = [r for r in tiers if r["engine"] == "neo" and r["scene"] == n and r["passed"] == "True"]
        best = min(eligible, key=lambda r: float(r["time_s"]))
        assert best["setting"] == label and int(best["tested"]) == 13 and int(best["numeric"]) == 13
        assert (base / label / "volume_frames").samefile(base / "pilot/volume_frames")
        cap, minimum = int(best["cap"]), int(best["minimum"])
        presets[n] = [cap, 0 if cap == minimum else minimum]
    prepare("pilot", "edition")
    freeze("edition", presets)
    updated = json.loads((base / "edition/freeze.json").read_text())
    for field in ("source", "volume_frames", "times", "set_id", "perfume"):
        assert old[field] == updated[field]
    # The liquid profile is byte-for-byte the existing frozen run.
    saved = base / "pilot/anonymous/perfume"
    assert (saved / "cost.jsonl").is_file()
    link = base / "edition/anonymous/perfume"
    link.parent.mkdir(exist_ok=True)
    if not link.exists():
        link.symlink_to(saved.resolve(), target_is_directory=True)
    assert link.samefile(saved)


if __name__ == "__main__":
    from pathlib import Path

    set_up(Path(sys.argv[1]))
    native("edition")
