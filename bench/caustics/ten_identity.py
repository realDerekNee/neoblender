"""Report all mismatches in the non-triggered product identity controls."""

import csv
import filecmp
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import Image

DATA = Path(__file__).resolve().parent / "r10-results"
ROOT = Path.cwd() / "target/paired"


def read(path):
    return json.loads(path.read_text())


def compare(a, b):
    assert (a["input"], a["seed"], a["spp"]) == (b["input"], b["seed"], b["spp"])
    assert a["flags"] == b["flags"]
    result = {
        "scene": a["name"],
        "timing_excluded": a["excluded"] or b["excluded"],
        "left": a["id"],
        "right": b["id"],
        "pixels": a["w"] * a["h"],
        "identical_f32": a["raw"] == b["raw"],
        "identical_png": a["png"] == b["png"],
    }
    for ext in ["f32", "png"]:
        (x_file,) = a["folder"].glob("*." + ext)
        (y_file,) = b["folder"].glob("*." + ext)
        assert filecmp.cmp(x_file, y_file, shallow=False) == result["identical_" + ext]
        if result["identical_" + ext]:
            result["pixels_" + ext] = 0
            result["peak_" + ext] = 0
            continue
        pair = []
        for r in (a, b):
            (path,) = r["folder"].glob("*." + ext)
            if ext == "f32":
                data = np.memmap(path, mode="r", dtype="<f4", shape=(r["h"], r["w"], 3))
                assert np.isfinite(data).all()
            else:
                data = np.asarray(Image.open(path).convert("RGB"), dtype="i2")
            pair.append(data)
        x, y = pair
        different = np.any(x.view("u4") != y.view("u4"), axis=-1) if ext == "f32" else np.any(x != y, axis=-1)
        result["pixels_" + ext] = int(different.sum())
        result["peak_" + ext] = float(np.max(abs(x - y)))
    return result


def main():
    source = read(DATA / "evidence.json")
    items = {}
    for key, ticket in source.items():
        for path, job in ticket["jobs"].items():
            rec = job["result"]
            if not rec or rec.get("name") not in ("volume", "phone_dark", "speaker_light"):
                continue
            assert "survival=true" not in str(rec["diagnostic"])
            rec.update(
                folder=ROOT / key / path,
                excluded=ticket["excluded"],
                id=key + "-" + rec["build"],
                flags=job["request"]["flags"],
            )
            items.setdefault((rec["name"], rec["seed"]), []).append(rec)
    rows = [compare(a, b) for group in items.values() for a, b in combinations(group, 2)]
    with (DATA / "identity.csv").open("w") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
