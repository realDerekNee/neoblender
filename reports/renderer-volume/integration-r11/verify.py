"""Offline verification of the paired Studio measurements. No Blender or network."""
import csv
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

D = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent).resolve()
PROOF = D / "proof"
BUILDS = ("base", "edge", "shaft")
SCENES = {
    "phone", "stage", "perfume", "phone_dark", "perfume_glass", "speaker_light",
    "water", "classroom", "monster", "spring", "junk",
}


def read(p):
    with p.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def image(p, digest):
    if hashlib.sha256(p.read_bytes()).hexdigest() != digest:
        raise ValueError(f"wrong image digest: {p}")
    with Image.open(p) as im:
        return np.array(im.convert("RGB"), dtype=np.int16)


def check():
    if not __debug__:
        raise ValueError("enable Python assertions")
    batches = defaultdict(dict)
    for row in read(D / "frames.csv"):
        b = row["build"]
        rows = batches[row["trial"]]
        assert b in BUILDS and b not in rows
        rows[b] = row
    assert len(batches) == 21
    assert {rows["base"]["scene"] for rows in batches.values()} == SCENES
    tickets = defaultdict(list)
    for line in (PROOF / "leases.jsonl").read_text().splitlines():
        q = json.loads(line)
        tickets[q["group"]].append(q)
    receipts = json.loads((PROOF / "renders.json").read_text())
    assert set(receipts) == set(batches)
    faults = defaultdict(list)
    for tag, rows in batches.items():
        assert set(rows) == set(BUILDS)
        a = rows["base"]
        path = D / "images" / tag
        assert path.parent == D / "images"
        large = a["mode"] == "instanced"
        ticket = tickets[tag + ("-trace" if large else "")]
        assert ticket[0]["op"] == "grant" and ticket[-1]["op"] == "release"
        assert len({v["pid"] for v in ticket}) == 1
        children = ticket[1:-1]
        assert all(c["rc"] == 0 and c["op"] == "child" for c in children)
        assert len(children) == (6 if large else 3)
        assert "|".join(v["key"] for v in children) == a["order"]
        refs = [image(path / f"ref{i}.png", h) for i, h in enumerate(a["reference_sha"].split("|"))]
        orig = image(path / "base.png", a["png_sha"])
        assert len(refs) == (2 if large else 1)
        assert orig.shape == tuple(map(int, reversed(a["size"].split("x")))) + (3,)
        for b in BUILDS:
            r = rows[b]
            for k in ("scene", "frame", "mode", "size", "spp", "seed", "blend_sha",
                      "reference_sha", "reference_spp", "order"):
                assert r[k] == a[k]
            rec = receipts[tag][b]
            assert rec["version"] == r["version"]
            assert rec["input"] == receipts[tag]["base"]["input"]
            assert len(rec["binary"]) == 64
            if large:
                assert rec["binary"] == receipts[tag]["base"]["binary"]
            assert rec["first_ms"] == float(r["first_ms"])
            assert rec["warm_ms"] / 1000 == float(r["seconds"]) > 0
            assert abs(rec["trace_ms"] - float(r["trace_ms"])) < 1e-9
            assert abs(rec["post_ms"] - float(r["post_ms"])) < 1e-9
            cur = orig if b == "base" else image(path / (b + ".png"), r["png_sha"])
            assert cur.shape == orig.shape and all(z.shape == cur.shape for z in refs)
            error = sum(int(np.sum((cur.astype(np.int32) - z)**2, dtype=np.int64)) for z in refs)
            assert error == int(r["sse"])
            assert cur.size * len(refs) == int(r["n_rgb"])
            assert math.sqrt(error / int(r["n_rgb"])) == float(r["rmse"])
            assert int(np.count_nonzero((cur != orig).any(2))) == int(r["changed_pixels"])
            assert int(np.abs(cur - orig).max()) == int(r["max_change"])
            ok = [float(r["seconds"]) <= float(a["seconds"]), error <= int(a["sse"])]
            assert list(map(str, ok)) == [r["speed_ok"], r["error_ok"]]
            if not all(ok):
                faults[b].append(tag)
    for b in BUILDS:
        assert "9 passed; 0 failed" in (PROOF / f"furnace-{b}.txt").read_text()
        suite = PROOF / f"physics-{b}"
        for profile in ("physics", "product"):
            for name, count in (("checks", 45), ("needle", 6)):
                results = [v for v in read(suite / (name + ".csv")) if v["run"] == profile]
                assert len(results) == count and all(v["passed"] == "True" for v in results)
            film = [v for v in read(suite / "cycles.csv") if v["profile"] == profile]
            assert len(film) == 9
            assert {v["case"] for v in film if v["spatial_passed"] == "False"} == {"port2", "port60"}
    print(f"{len(batches)} tickets / {3 * len(batches)} outputs verified")
    for b in BUILDS[1:]:
        print(b, "FAIL" if faults[b] else "check visual review", ", ".join(faults[b]))


if __name__ == "__main__":
    check()
