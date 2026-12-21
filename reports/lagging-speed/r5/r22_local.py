"""Offline recheck of native benchmark PNGs against the exact R22 box and edge implementation.
Usage: python r22_local.py path/to/r22 path/to/captures report_dir keys...
The original R4 path exports opaque RGBA; validate opacity before taking RGB.
"""
import csv
from pathlib import Path
import json
import hashlib
import sys

import numpy as np
from PIL import Image


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def rgb(path):
    with Image.open(path) as im:
        assert im.format == "PNG" and im.size == (1280, 720) and im.mode in ("RGB", "RGBA")
        if im.mode == "RGBA":
            assert im.getchannel("A").getextrema() == (255, 255)
        return np.array(im.convert("RGB"))


def check(bench, base, out, batches):
    sys.path.insert(0, str(bench / "bench/unified"))
    import plan
    from quality import crop_results
    scene, = [d for d in plan.data(plan.HERE / "suite.json")["development"] if d["id"] == "speaker_light"]
    assert scene["blend_sha256"] == digest(base / "speaker_light.blend")
    assert scene["source_sha256"] == digest(base / "speaker_light.nb")
    assert plan.data(plan.HERE / "speaker.json") == plan.data(out / "regions.json")
    ref = base / "speaker_light.png"
    reference = rgb(ref)
    regions = plan.regions(scene, reference)
    assert len(regions) == 12
    for batch in batches:
        root = base / batch / "s"
        with (out / (batch + "-regions.csv")).open() as f:
            local = {(r["run"], r["box"]): r for r in csv.DictReader(f)}
        with (out / (batch + "-gates.csv")).open() as f:
            gates = list(csv.DictReader(f))
        control, = [a for a in gates if a["arm"] == "Cycles"]
        def display(row):
            path, = (root / row["run"]).glob("*.png")
            assert row["display"] == digest(path) and row["ticket"] == control["ticket"]
            return rgb(path)
        cycles = display(control)
        rows = []
        for row in gates:
            if row["arm"] == "Cycles":
                continue
            verdict = crop_results(regions, display(row), cycles, reference)
            for result in verdict:
                name, x, y, w, h = result.pop("box")
                if (row["run"], name) in local:
                    orig = local[row["run"], name]
                    assert int(orig["grad_num"]) == result["neo_dot"]
                    assert int(orig["sse"]) == result["neo_sse"]
                    assert (orig["gradient_ok"] == "True") == result["sharpness_pass"]
                rows.append(dict(batch=batch, ticket=row["ticket"], arm=row["arm"], seed=row["seed"],
                                 run=row["run"], name=name, x=x, y=y, w=w, h=h, **result,
                                 neo=row["display"], cycles=control["display"], reference=digest(ref)))
        with (out / (batch + "-display.csv")).open("w") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        for arm in sorted(set(z["arm"] for z in rows)):
            a = [z for z in rows if z["arm"] == arm]
            print(batch, arm, len(a), *(sum(z[t] for z in a) for t in ("rmse_pass", "sharpness_pass", "passed")),
                  sorted(set((z["name"], z["seed"]) for z in a if not z["passed"]))[:4])


if __name__ == "__main__":
    check(*(Path(p).resolve() for p in sys.argv[1:4]), sys.argv[4:])
