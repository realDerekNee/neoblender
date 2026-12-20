"""Assemble human-readable fixed-window tables. Exclude all anonymous pixels and times."""

from session8 import base, scenes
from evidence import table, load
from references import frames, key, root
from pathlib import Path
import json, shutil, sys, csv, subprocess, hashlib
import branches
import numpy as np
from crops8 import hero, patch, W, bottle
from details8 import examine
from scipy.ndimage import gaussian_filter


def write(out, tag):
    proof = out / "proof"
    proof.mkdir(exist_ok=True, parents=True)
    bottle(tag, out)
    examine(tag, out, 1792, 144)
    from PIL import Image

    data = []
    replays = []
    for i in [6, 31, 36]:
        paths = [base / tag / d / "perfume" / f"{i-1:03d}.png" for d in ("study", "take")]
        if all(p.exists() for p in paths):
            assert paths[0].with_suffix(".nb").read_bytes() == paths[1].with_suffix(".nb").read_bytes()
            a, b = [np.array(Image.open(p).convert("RGB"), dtype=np.int16) for p in paths]
            delta = np.abs(a - b)
            replays.append(
                dict(
                    frame=i,
                    study=paths[0],
                    timed=paths[1],
                    pixels=delta.shape[0] * delta.shape[1],
                    changed=int(np.any(delta != 0, axis=2).sum()),
                    maximum=int(delta.max()),
                    mean_abs=delta.mean(),
                    over_one=int(np.any(delta > 1, axis=2).sum()),
                )
            )
        ref = hero("perfume", i)
        z = patch(ref, 720, 690, 244, 124) @ W
        for name, p in [
            ("r7", base.parent / "vol7/tiers/take/perfume" / f"{i-1:03d}.png"),
            (tag, base / tag / "study/perfume" / f"{i-1:03d}.png"),
            ("cycles", ref),
        ]:
            g = patch(p, 720, 690, 244, 124) @ W
            hp = g - gaussian_filter(g, 1.1)
            low = gaussian_filter(g - z, 4.0)
            data.append(
                dict(
                    frame=i,
                    renderer=name,
                    file=p,
                    mean=g.mean(),
                    strong=int((hp >= 45).sum()),
                    high_freq_std=hp.std(),
                    low_freq_error_std=low.std(),
                )
            )
    table(proof / "body.csv", data)
    if replays:
        table(proof / "reruns.csv", replays)
    trials = []
    for candidate in ("matched", "guide", tag, "study-32", "study-64"):
        d = base / candidate / "windows"
        for k, n in [("energy", 4), ("sixteen", 16)]:
            f = d / (k + ".csv")
            if not f.exists():
                continue
            for row in csv.DictReader(f.open()):
                if row["renderer"] != candidate and candidate != "matched":
                    continue
                if row["renderer"] != candidate and n == 16:
                    continue
                values = np.fromstring(row["means"], sep=" ")
                assert len(values) == (8 if row["renderer"] == "cycles" else n)
                vals = dict(sets=len(values), spp=256 if row["renderer"] == "cycles" else 512, **row)
                trials.append(vals)
    table(proof / "windows.csv", trials)
    branches.home = base / "cpu-passes"
    branches.compare(["parts", "spatial", "cad4", "cad16", "cad32", tag])
    shutil.copyfile(branches.home / "parts.csv", proof / "paths-cpu.csv")
    branches.home = base / "passes"
    branches.compare(["parts", "parts-legacy"])
    shutil.copyfile(branches.home / "parts.csv", proof / "paths-metal-control.csv")
    for file in ("normal-tests.log", "metal-tests.log", "freeze.json", "pipeline-1792-144-42/stages.csv"):
        path = base / tag / file
        if path.exists():
            shutil.copyfile(path, proof / path.name)
    for file in ("saved.json", "build-pilot.log", "slots.log"):
        shutil.copyfile(base / file, proof / file)
    rows = []
    for scene in scenes:
        f = base / tag / "take" / scene / "cost.jsonl"
        entries = load(f) if f.exists() else []
        for r in entries:
            i = int(r["name"]) + 1
            assert (
                i in frames
                and (f.parent / (r["name"] + ".nb")).read_bytes()
                == (base.parent / "vol5/edition" / scene / (r["name"] + ".nb")).read_bytes()
            )
            rows.append(
                dict(
                    scene=scene,
                    frame=i,
                    cap=r["spp"],
                    minimum=r.get("minimum", r["spp"]),
                    effective=r.get("effective", r["spp"]),
                    trace_ms=r["trace"],
                    oidn_ms=r["denoise"],
                    total_ms=r["total"],
                    to_png_ms=r["png"],
                    cold=r["first"],
                )
            )
    if rows:
        table(proof / "profile.csv", rows)


if __name__ == "__main__":
    write(Path(sys.argv[1]), sys.argv[2])
