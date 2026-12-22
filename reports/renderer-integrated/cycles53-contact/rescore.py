"""Offline only. Read archived native RGB8 frames and exact, unscaled contact sheet rectangles."""
import argparse
import ast
import csv
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image


def load(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def pixels(p, digest=None):
    if digest is not None and sha(p) != digest:
        raise ValueError(str(p))
    with Image.open(p) as im:
        return np.asarray(im.convert("RGB"))


def write(p, values):
    with p.open("w", newline="") as out:
        w = csv.DictWriter(out, list(values[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(values)


def measure(im, ref):
    assert im.shape == ref.shape
    diff = im.astype("int32") - ref
    sq = int((diff * diff).sum(dtype="int64"))
    grad, denom = 0, 0
    for axis in (0, 1):
        x = np.diff(im.astype("int32"), axis=axis)
        y = np.diff(ref.astype("int32"), axis=axis)
        grad += int((x * y).sum(dtype="int64"))
        denom += int((y * y).sum(dtype="int64"))
    return dict(n=ref.size, sse=sq, rmse=(sq / ref.size)**.5, bias=float(diff.mean()),
                edge_projection=grad / denom if denom else "")


def rect(arr, box):
    _, x, y, w, h = box
    return arr[y:y+h, x:x+w]


def compare(out, scene, group, seed, label, box, reference, image, target):
    out.append(dict(scene=scene, group=group, seed=seed, variant=label, region=box,
                    reference=reference, **measure(image, target)))


def main(p):
    root = p.native / "speaker_light/000"
    s = load(p.refs / "index.json")
    info = s["speaker_light"]
    old = pixels(p.native / "oldref.png", load(p.native / "oldref.txt")["png"])
    current = pixels(root / "reference.png", info["display"])
    archive = pixels(p.r15 / "common.png", "1bed649b699d4433022c0a21c4b228e574a69197d9ffa8adec10a6ed3e416a30")
    targets = {"5.2.3-cpu512": old, "5.3-studio512": current, "5.3-mini8192": archive}
    ledger = {(v["arm"], int(v["seed"])): v for v in csv.DictReader((p.native / "seeds.txt").open())}
    rows = []
    for seed in [365, 2027, 7919, 1709, 8867, 3209]:
        trial = load(root / f"seed-{seed}.json")
        assert ledger["boundary", seed]["sha"] == trial["sha256"][0]
        for k, file in (("prod0", p.native / f"r1-{seed}.png"),
                        ("prod5", p.native / f"r2-{seed}.png"),
                        ("boundary", root / f"neo-{seed}.png"),
                        ("cycles53", root / f"cycles-{seed}.png")):
            im = pixels(file, trial["display"].get(file.name))
            for name, ref in targets.items():
                for box in [["full", 0, 0, 1280, 720], *info["boxes"]]:
                    compare(rows, "speaker_light", "contact", seed, k, box[0], name, rect(im, box), rect(ref, box))
    # Each audit maps the coordinates on the published PNG to a 1:1 RGB source rectangle.
    for manifest in sorted(p.panels.glob("*-audit.csv")):
        tag = manifest.stem.split("-")[0]
        panels = defaultdict(list)
        for r in csv.DictReader(manifest.open()):
            panels[r["chart"],r["box"]].append(r)
        art = {}
        for (file, name), columns in panels.items():
            if file not in art:
                art[file] = pixels(p.panels / file)
            seed = int(Path(file).stem.split("-")[1])
            pieces = []
            for row in columns:
                assert row["byte_exact"] == "True"
                x, y, u, v = ast.literal_eval(row["original"])
                a, b, c, d = ast.literal_eval(row["placed"])
                assert (u-x, v-y) == (c-a, d-b)
                pieces.append(art[file][b:d, a:c])
            assert np.array_equal(archive[y:v, x:u], pieces[0])
            for i in range(2, len(pieces)):
                label = Path(columns[i]["source"]).parts[-1 if tag == "matched" else -2][0]
                for target, ref in targets.items():
                    compare(rows, "speaker_light", "R5-"+tag, seed, label, name, target,
                            pieces[i], ref[y:v, x:u])
    # Studio 5.3 snapshots straddle a whole batch. These are not individual MacBook ablations.
    for scene, data in s.items():
        if not data["images"]:
            continue
        assert data["db"] > 40
        ref = current if scene == "speaker_light" else pixels(p.refs / (scene+".png"), data["display"])
        for fname, digest in data["images"].items():
            _, rev, _, seed = Path(fname).stem.rsplit("-", 3)
            assert digest
            im = pixels(p.refs / fname, digest)
            assert im.shape == ref.shape
            for box in [["full",0,0,ref.shape[1],ref.shape[0]], *data["boxes"]]:
                compare(rows, scene, "studio", int(seed), "R"+rev, box[0], "5.3-progressive",
                        rect(im, box), rect(ref, box))
    write(p.out / "pixels.csv", rows)
    results = []
    for variant in ["contact", "R5-matched", "studio"]:
        groups = defaultdict(dict)
        for row in rows:
            if row["group"] != variant:
                continue
            key = (row["scene"], row["region"], row["reference"])
            groups[key].setdefault(row["variant"], {})[row["seed"]] = row
        for (scene, box, ref), arms in groups.items():
            pairs = {"contact": [("prod0","prod5"), ("prod5","boundary")],
                     "R5-matched":[("A","D")],"studio":[("R24","R25")]}[variant]
            for a,b in pairs:
                left, right = arms[a], arms[b]
                assert sorted(left) == sorted(right)
                def pooled(v):
                    return (sum(x["sse"] for x in v.values()) / sum(x["n"] for x in v.values()))**.5
                results.append(dict(scene=scene, group=variant, before=a, after=b, region=box,
                                    reference=ref, seeds=len(left), rmse_before=pooled(left),
                                    rmse_after=pooled(right), delta=pooled(right)-pooled(left),
                                    closer=sum(right[i]["sse"] < left[i]["sse"] for i in left),
                                    farther=sum(right[i]["sse"] > left[i]["sse"] for i in left)))
    write(p.out / "directions.csv", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("native", "refs", "r15", "panels", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    main(parser.parse_args())
