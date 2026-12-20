"""Matched RGB errors in AgX code values, 1920x1080. No reference paths in render code."""

import csv, hashlib, sys
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter as blur
from plates9 import hero, old
from review9 import dump
from inspect_stages import W

base = Path("target/vol10")
proof = Path("reports/renderer-volume/round9/proof")


def read(f):
    with f.open() as h:
        return list(csv.DictReader(h))


def key(r):
    return r["scene"], int(r["frame"])


cycles = {key(r): r for r in read(proof / "accepted.csv") if r["engine"] == "cycles"}
r9 = {key(r): r for r in read(proof / "r7/scores.csv")}
prior = {key(r): r for r in read(proof / "accepted.csv") if r["engine"] == "neo"}
assert len(cycles) == len(r9) == 39 and cycles.keys() == r9.keys()


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load(p, h=None):
    if h is not None:
        assert sha(p) == h, str(p)
    with Image.open(p) as im:
        assert im.size == (1920, 1080)
        return np.asarray(im.convert("RGB"), dtype=np.int16)


def grid(a, b):
    # exact integer sum of squared RGB differences via summed area table
    rgb = np.square(a - b, dtype=np.int32).sum(axis=-1, dtype=np.int32)
    u = np.pad(rgb, ((1, 0), (1, 0))).cumsum(0, dtype=np.int64).cumsum(1)
    v = u[yy + 144, xx + 208] + u[yy, xx] - u[yy + 144, xx] - u[yy, xx + 208]
    return int(u[-1, -1]), v


xx, yy = np.meshgrid(
    np.unique(np.r_[0 : 1920 - 208 : 32, 1920 - 208]), np.unique(np.r_[0 : 1080 - 144 : 32, 1080 - 144])
)


def rmse(a):
    return np.mean(np.square(a, dtype=np.float64)) ** 0.5


def at(a, x, y, w=208, h=144):
    return a[y : y + h, x : x + w]


def details(n, i, t, a):
    ret = {}
    if n == "perfume":
        area = at(a, 720, 690, 244, 124)
        d = area - at(t, 720, 690, 244, 124)
        e = d @ W
        ret.update(
            body=rmse(d),
            grain=rmse(e - blur(e, 1.1)),
            low=rmse(blur(e, 4)),
            rough=np.std(area @ W - blur(area @ W, 1.1)),
        )
    if n == "stage":
        d = at(a - t, 64, 640)
        ret.update(strip=rmse(d), bias=np.mean(d @ W), soft=rmse(blur(d @ W, 4)))
    if n == "perfume" and i == 56:
        ret.update(foot=rmse(at(a - t, 1088, 320)))
    return ret


def pair(n, i, path):
    e = cycles[n, i]
    ref = hero(n, i)
    t = load(ref, e["reference"])
    c = load(e["path"], e["sha256"])
    a = load(path)
    assert sha(path) != e["reference"] and sha(path) != e["sha256"]
    r = load(prior[n, i]["path"], prior[n, i]["sha256"])
    f, g = grid(a, t)
    fc, gc = grid(c, t)
    _, gr = grid(r, t)
    rgn = np.unravel_index(gr.argmax(), gr.shape)
    mine = np.unravel_index(g.argmax(), g.shape)
    ct = np.unravel_index(gc.argmax(), gc.shape)
    ret = dict(
        scene=n,
        frame=i,
        path=str(path),
        sha256=sha(path),
        cycles=e["sha256"],
        ref=e["reference"],
        sse=f,
        cy_sse=fc,
        full=(f / t.size) ** 0.5,
        cy_full=(fc / t.size) ** 0.5,
        tiles_pass=int((g <= gc).sum()),
        tiles=g.size,
    )
    for name, k in [("frozen", rgn), ("worst", mine), ("their", ct)]:
        ret.update(
            {
                name + "_x": int(xx[k]),
                name + "_y": int(yy[k]),
                name: (g[k] / (208 * 144 * 3)) ** 0.5,
                "cy_" + name: (gc[k] / (208 * 144 * 3)) ** 0.5,
            }
        )
    for arr, p in [(a, ""), (c, "cy_")]:
        ret.update({p + k: v for k, v in details(n, i, t, arr).items()})
    return ret


def show(rows):
    for n in ["perfume", "stage", "phone"]:
        subset = sorted((r for r in rows if r["scene"] == n), key=lambda r: int(r["frame"]))
        if not subset:
            continue
        print(n, len(subset))
        for k in [
            "full",
            "frozen",
            "worst",
            "their",
            "body",
            "grain",
            "rough",
            "low",
            "strip",
            "bias",
            "soft",
            "foot",
        ]:
            values = [
                (int(r["frame"]), abs(float(r[k])), abs(float(r["cy_" + k])))
                for r in subset
                if r.get(k, "") != ""
            ]
            if not values:
                continue
            bad = [i for i, x, y in values if x > y]
            print(
                k, len(values) - len(bad), np.round(np.mean([s[1:] for s in values], axis=0), 4), "lost", bad
            )


if __name__ == "__main__":
    tag = sys.argv[1]
    rows = []
    for n, i in sorted(cycles):
        path = (
            Path(r9[n, i]["path"])
            if tag == "r9"
            else old(n, i) if tag == "r8" else base / tag / "study" / n / f"{i-1:03d}.png"
        )
        if not path.exists():
            continue
        if tag == "r9":
            assert sha(path) == r9[n, i]["file_sha"]
        rows.append(pair(n, i, path))
    dump(base / (tag + ".csv"), rows)
    show(rows)
