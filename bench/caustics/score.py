"""Single reference, fixed crops and measured quality envelopes. No renderer-specific target."""

import csv
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from run import out, scenes, size, studio
from scipy.ndimage import uniform_filter

# Frozen at the 32 spp preview stage. Coordinates are full-resolution, x1/y1 exclusive.
boxes = {
    "perfume_glass": ((500, 232, 784, 526), (484, 532, 804, 716)),
    "whisky": ((194, 98, 450, 226), (192, 233, 449, 352)),
    "ring": ((258, 29, 379, 109), (230, 89, 414, 319)),
    "water": ((173, 23, 359, 267), (312, 251, 480, 354)),
}
quality = ("PSNR", "SSIM", "edge", "subject", "secondary")


def load(file):
    return np.asarray(Image.open(file).convert("RGB"), dtype=np.float32) / 255.0


def csvfile(dest, rows):
    if not rows:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=rows[0].keys())
        wr.writeheader()
        wr.writerows(rows)


def db(error):
    return round(float(-10 * np.log10(max(float(np.mean(error, dtype=np.float64)), 1.0e-16))), 5)


def roi(rect):
    x, y, u, v = rect
    return np.s_[y:v, x:u]


def avg(v):
    return uniform_filter(v, (7, 7, 1))


class Metrics:
    def __init__(self, name):
        self.name = name
        self.folder = out / "reference" / name
        if name == "water":
            import os
            if os.getenv("INTEGRATED_WATER_REF"):
                self.folder = Path(os.environ["INTEGRATED_WATER_REF"])
        self.r = r = load(self.folder / "ref.png")
        assert r.shape == (*size(name)[::-1], 3)
        if name == scenes[0]:
            assert np.array_equal(r, load(studio / "ref/perfume_glass_cycles_8192spp.png"))
        self.m = avg(r)
        self.v = (avg(r * r) - self.m * self.m) * (49 / 48)
        hp = ((r - uniform_filter(r, (3, 3, 1))) ** 2).mean(-1)
        self.edge = hp >= np.quantile(hp, 0.90)
        # Two disjoint sample halves. Their difference divided by sqrt(2)
        # estimates the error scale of two independent 8192 spp evaluations.
        self.delta = load(self.folder / "A.png") - load(self.folder / "B.png")

    def score(self, y):
        v = self.r - y
        e = np.mean(v * v, axis=-1)
        m = avg(y)
        vy = (avg(y * y) - m * m) * (49 / 48)
        cv = (avg(y * self.r) - m * self.m) * (49 / 48)
        ssim = (2 * self.m * m + 1e-4) / (self.m**2 + m * m + 1e-4) * (2 * cv + 9e-4) / (self.v + vy + 9e-4)
        rect, sec = map(roi, boxes[self.name])
        return {
            "PSNR": db(e),
            "SSIM": round(float(ssim[3:-3, 3:-3].mean(dtype=np.float64)), 7),
            "edge": db(e[self.edge]),
            "subject": db(e[rect]),
            "secondary": db(e[sec]),
            "outlier": int((np.abs(v).max(-1) > 24.0001 / 255).sum()),
            "subject_bias": round(float(-255 * v[rect].mean()), 4),
            "secondary_bias": round(float(-255 * v[sec].mean()), 4),
        }

    def noise(self):
        # Squared residual floor per pixel, in the common reference's signal range.
        y = self.r + self.delta / np.sqrt(np.float32(2))
        return self.score(y)


def read(path):
    return json.loads(path.read_text())


def candidates(name):
    if name == scenes[0]:
        for key, rows in read(studio / "results.json")[name].items():
            if key.startswith("cyc_"):
                for r in rows:
                    if r["spp"] >= 64:
                        yield "eq5_" + (key.split("denoise")[-1].strip("_") or "default"), r
    for file in sorted(out.glob("cycles*/" + name + "/*.json")):
        for r in read(file):
            yield file.parents[1].name, r
    for file in sorted(out.glob("*/" + name + "/results.json")):
        tag = file.parents[1].name
        if tag in ["sharp", "preview"]:
            continue
        for r in read(file):
            yield tag, r


def measure(name):
    ref = Metrics(name)
    cache_file = out / "scores" / (name + ".json")
    cache_file.parent.mkdir(exist_ok=True)
    cache = read(cache_file) if cache_file.is_file() else {}
    noise = ref.noise()
    rows = []
    refkey = hashlib.sha256(ref.r.tobytes() + str(boxes[name]).encode()).hexdigest()
    for tag, r in candidates(name):
        assert r["device"].lower() == "metal" and (r["w"], r["h"]) == size(name)
        file = Path(r["png"])
        key = refkey + hashlib.sha256(file.read_bytes()).hexdigest()
        if key not in cache:
            cache[key] = ref.score(load(file))
        engine = "cycles" if tag.startswith(("eq5", "cycles")) else "classic" if tag == "classic" else "nb"
        row = dict(
            scene=name,
            engine=engine,
            tag=tag,
            seed=r.get("seed", "eq5"),
            spp=r["spp"],
            ms=round(r["warm_ms"], 3),
            first=round(r["first_ms"], 3),
            trace=round(r.get("trace_ms", 0), 3) or "",
            denoise=round(r.get("denoise_ms", 0), 3) or "",
            **cache[key],
            path=str(file.relative_to(out.parent)),
        )
        rows.append(row)
    base = next(r for r in rows if r["engine"] == "classic" and r["spp"] == 128)
    for r in rows:
        r["meets128"] = all(r[k] >= base[k] for k in quality)
        r["meetsNoise"] = all(r[k] >= noise[k] for k in quality)
        r["miss128"] = " ".join(k for k in quality if r[k] < base[k])
    cache_file.write_text(json.dumps(cache))
    return rows, dict(scene=name, **noise)


def profile(name):
    log = (out / "probe/profile" / name / "render.log").read_text()
    pattern = r"queue/raygen/resolve=([.0-9]+)ms traversal=([.0-9]+)ms .*?shading=([.0-9]+)ms shadow traversal=([.0-9]+)ms"
    times = np.array(re.findall(pattern, log), float)
    assert len(times) >= 3
    v = times[-2:].mean(axis=0)
    a, b = [load(out / f"probe/raw{seed}" / name / f"{name}_128spp.png") for seed in (42, 171)]
    noise = np.mean((a - b) ** 2, axis=-1) / 2
    blocks = noise.reshape(len(a) // 8, 8, a.shape[1] // 8, 8).mean((1, 3)).flatten()
    top = np.sort(blocks)[::-1][: int(len(blocks) * 0.05)].sum() / blocks.sum()
    return {
        "scene": name,
        "queue_ms": round(v[0], 3),
        "hit_ms": round(v[1], 3),
        "shade_ms": round(v[2], 3),
        "shadow_ms": round(v[3], 3),
        "raw128_noise_db": db(noise),
        "top5pct": round(float(top), 5),
        "subject_share": round(float(noise[roi(boxes[name][0])].sum() / noise.sum()), 5),
        "secondary_share": round(float(noise[roi(boxes[name][1])].sum() / noise.sum()), 5),
    }


if __name__ == "__main__":
    rows, floors, profiles = [], [], []
    for name in sys.argv[1:] or scenes:
        if (out / "probe/profile" / name / "results.json").exists():
            profiles.append(profile(name))
            print(profiles[-1])
        if not (
            (out / "reference" / name / "ref.png").exists()
            and (out / "classic" / name / "results.json").exists()
        ):
            continue
        rs, noise = measure(name)
        floors.append(noise)
        rows += rs
        print(noise)
        for r in rs:
            print(
                r["tag"],
                r["spp"],
                round(r["ms"]),
                *[r[k] for k in quality],
                r["outlier"],
                r["miss128"] or "pass",
            )
    if len(sys.argv) == 1:
        csvfile(out / "scores.csv", rows)
        csvfile(out / "noise.csv", floors)
        csvfile(out / "profile.csv", profiles)
