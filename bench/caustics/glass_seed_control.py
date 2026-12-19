"""Repeat the published native comparison changing only the adaptive seed."""

import csv
import json

from glass_equal import criteria
from glass_report import base, candidate, configs, folder, size
from glass_score import evaluate
from score import csvfile, load


def audit(name):
    w = size(name)[0]
    dest = base / str(w) / name
    original = folder(name, w)
    (meta,) = json.loads((original / "combine.json").read_text())
    assert meta["spp"] == 8192 and not meta["denoise"]
    ref = load(original / "ref.png")
    (info,) = json.loads((dest / candidate(name, w) / "results.json").read_text())
    assert (info["spp"], info["seed"]) == (3072, 42)
    neo = evaluate(name, w, ref, load(info["png"]))
    pair = []
    for tag in ("adaptive", "adaptive42"):
        file = dest / "cycles" / (tag + ".json")
        v = json.loads(file.read_text())
        pair.append((v, evaluate(name, w, ref, load(file.with_suffix(".png")))))
    (a, old), (b, new) = pair
    for k in (
        "scene",
        "w",
        "h",
        "version",
        "clamp",
        "glossy",
        "exposure",
        "look",
        "device",
        "gpus",
        "spp",
        "count",
        "offset",
        "threshold",
        "denoise",
        "persistent_warmup",
    ):
        assert a[k] == b[k], k
    assert (a["seed"], b["seed"], b["count"], b["denoise"]) == (117, 42, 8192, True)
    assert abs(b["threshold"] - 0.01) < 1.0e-6
    if (base / "products.csv").exists():
        with (base / "products.csv").open() as f:
            prev = next(r for r in csv.DictReader(f) if r["scene"] == name)
        assert prev["tag"] == info["tag"]
        assert abs(float(prev["candidate_psnr"]) - neo["psnr"]) < 0.0001
        assert abs(float(prev["adaptive_psnr"]) - old["psnr"]) < 0.0001
    return {
        "scene": name,
        "w": w,
        "tag": info["tag"],
        "reference": meta["seed_source"],
        "neo42": neo["psnr"],
        "cycles117": old["psnr"],
        "cycles42": new["psnr"],
        "delta117": round(neo["psnr"] - old["psnr"], 5),
        "delta42": round(neo["psnr"] - new["psnr"], 5),
        "misses117": " ".join(k for k in criteria if neo[k] < old[k]),
        "misses42": " ".join(k for k in criteria if neo[k] < new[k]),
    }


if __name__ == "__main__":
    rows = [audit(n) for n in configs]
    csvfile(base / "seed-control.csv", rows)
    for r in rows:
        print(r["scene"], r["delta117"], r["delta42"], r["misses42"])
