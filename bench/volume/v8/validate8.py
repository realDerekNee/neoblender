"""Verify all scene pairs, including the two controls, before aggregating timings."""

from session8 import base, align, saved, scenes
from references import root, key, frames, lease
from measure import digest
from evidence import table, load
import json, os, sys, subprocess, shutil
from pathlib import Path


def check(tag, out):
    out.mkdir(exist_ok=True, parents=True)
    rows = []
    exe = base / tag / "volume_ir"
    meta = json.loads((base / "saved.json").read_text())
    for n in [*scenes, "crescent"]:
        item = meta[n]
        align(n)
        assert digest(item["path"]) == item["sha256"] and item["engine"] == "CYCLES"
        for i in frames if n in scenes else [36]:
            label = key(n, i)
            d = root / "hero" / label
            source = base.parent / "vol5/edition" / n / f"{i-1:03d}.nb"
            snapshot = d / (label + ".nb")
            assert lease.canonical(source) == lease.canonical(snapshot), (n, i)
            doc = json.loads(
                subprocess.check_output([exe, source], env=dict(os.environ, RAYON_NUM_THREADS="2"))
            )
            ref = json.loads((d / "scene.json").read_bytes())
            a, b = (s["environment"]["fog_box"] for s in [doc, ref])
            diff = []
            for left, right, k in [
                (a, b, "steps"),
                (a.get("liquid") or {}, b.get("liquid") or {}, "guide"),
                (a.get("liquid") or {}, b.get("liquid") or {}, "ior"),
            ]:
                if left.get(k) != right.get(k):
                    diff.append(k)
                    left.pop(k, None)
                    right.pop(k, None)
            assert doc == ref, (n, i, [k for k in doc if doc[k] != ref.get(k)])
            assert ref["environment"].get("volume_bounces", 0) == saved(n)["volume_bounces"]
            data = load(d / "timings.jsonl")
            assert [r["seed"] for r in data] == [117 + j * 7919 for j in range(8)]
            assert all(r["samples"] == 256 and r["net"] > 0 and r["view"] == "AgX" for r in data)
            rows.append(
                dict(
                    scene=n,
                    frame=i,
                    source_sha=digest(source),
                    snapshot_sha=digest(snapshot),
                    ir_sha=digest(d / "scene.json"),
                    reference_sha=digest(d / "reference-2048.png"),
                    proposal_only=" ".join(diff),
                    cycles_samples=sum(r["samples"] for r in data),
                )
            )
    table(out / "scene-check.csv", rows)
    shutil.copy2(base / "saved.json", out / "saved.json")
    print("validated", len(rows))


if __name__ == "__main__":
    check(sys.argv[1], Path(sys.argv[2]))
