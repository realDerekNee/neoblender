"""Read paired final RGB and native outputs. No rendering or fitted thresholds."""

import csv
import statistics
import sys
from pathlib import Path

import numpy as np
import ten_pair as ten
from scipy.ndimage import gaussian_filter, uniform_filter

# ten_pair installs the two release import paths.
# isort: split
import product_controls
from equal_noise import load, score, valid_energy

R = ten.target / "paired"
# Fixed original regions, including the integration team's 200% inspection.
BOXES = {
    "perfume_glass": ((500, 232, 784, 526), (484, 532, 804, 716)),
    "water": ((173, 23, 359, 267), (312, 251, 480, 354)),
}
REVIEW = {"dark": (619, 393, 678, 462), "right": (710, 304, 775, 475), "reflection": (495, 525, 785, 720)}


def roi(box):
    x, y, u, v = box
    return np.s_[y:v, x:u]


def db(diff):
    return -10 * np.log10(max(float(np.mean(diff, dtype=np.float64)), 1e-16))


def detail(name, image, reference):
    a, b = map(roi, BOXES[name])
    x, y = (z.astype("f4") for z in (image, reference))
    d = x - y
    e = (d**2).mean(-1)

    def avg(z):
        return uniform_filter(z, (7, 7, 1))

    u, v = avg(x), avg(y)
    ssim = (
        (2 * u * v + 0.0001)
        / (u * u + v * v + 0.0001)
        * (2 * (avg(x * y) - u * v) * (49 / 48) + 0.0009)
        / ((avg(x * x) - u * u + avg(y * y) - v * v) * (49 / 48) + 0.0009)
    )
    ed = ((y - uniform_filter(y, (3, 3, 1))) ** 2).mean(-1)
    out = {
        "PSNR": db(e),
        "SSIM": float(ssim[3:-3, 3:-3].mean(dtype=np.float64)),
        "edge": db(e[ed >= np.quantile(ed, 0.90)]),
        "subject": db(e[a]),
        "secondary": db(e[b]),
        "outlier": int((abs(d).max(-1) > 24.0001 / 255).sum()),
    }
    if name == "water":
        streak = roi((354, 272, 467, 348))
        g = gaussian_filter(d, (1.5, 1.5, 0), mode="reflect")
        lum = np.array([0.2126, 0.7152, 0.0722], np.float32)
        out.update(
            filtered=db(g * g),
            table_lp=db(g[b] ** 2),
            glass_lp=db(g[a] ** 2),
            streak_lp=db(g[streak] ** 2),
            table_p99=float(np.quantile(abs(g[streak] @ lum) * 255, 0.99)),
            glass_p99=float(np.quantile(abs(g[a] @ lum) * 255, 0.99)),
        )
    if name == "perfume_glass":
        out.update({k: float(np.mean(abs(d[roi(v)])) * 255) for k, v in REVIEW.items()})
    return out


def reference(name):
    if name == "water":
        ready = sorted(R.glob("t*/water_ref/combine/result.json"))
        if not ready:
            return None, None
        base = ready[0].parents[1]
        product_controls.check(ten.read(ready[0])["transport"], ten.from_file(ten.release, name))
        return base / "linear.npy", base / "ref.png"
    if name == "perfume_glass":
        base = ten.home / "integrated/r11/references" / name
    elif name in ("classroom", "monster"):
        base = ten.release / "production" / name
    else:
        return None, None
    receipt = ten.read(base / "receipt.json")
    saved = ten.from_file(ten.release, name)
    assert receipt["source"] == saved["sha256"]
    assert receipt["linear"] == ten.sha(base / "common.npy")
    if name == "perfume_glass":
        assert receipt["args"]["spp"] == 8192 and not receipt["row"]["adaptive"]
        assert receipt["row"]["denoiser"] == "NONE"
        product_controls.check(receipt["row"]["transport"], saved)
        assert receipt["png"] == ten.sha(base / "common.png")
        return base / "common.npy", base / "common.png"
    return base / "common.npy", None


def files(f, a):
    if a["name"] in ten.BLENDS and a.get("backend") != "production":
        if "post" not in a:
            return None, None
        stem = f / "post" / str(len(a["ms"]) - 1)
        raw, pic = stem.with_suffix(".rgb"), stem.with_suffix(".png")
        assert ten.sha(raw) == a["linear"]
    else:
        (raw,) = f.glob("*.f32")
        (pic,) = f.glob("*.png")
        assert ten.sha(raw) == a["raw"]
    assert ten.sha(pic) == a["png"]
    return raw, pic


def measure(f, rec):
    name = rec["name"]
    ref, display = reference(name)
    if name in ("spring", "junk") and (f.parent / "reference.json").is_file():
        src = ten.read(f.parent / "reference.json")
        ref = f.parent / "reference.npy"
        assert ten.sha(ref) == src["linear"] and src["owner"] == ten.read(f / "request.json")["owner"]
    a = {
        "scene": name,
        "build": rec["build"],
        "seed": rec["seed"],
        "spp": rec["spp"],
        "w": rec["w"],
        "h": rec["h"],
        "raw": rec["raw"],
        "png": rec.get("png", ""),
        "ticket": f.parents[1].name,
    }
    if name in ten.BLENDS and rec.get("backend") != "production":
        a["mode"] = str(rec["triggered"])
        a["linear"] = rec.get("linear", "")
        if "ms" in rec:
            a["ms"] = statistics.median(rec["ms"][1:])
            a["trace"] = statistics.median(rec["row"]["trace_ms"][1:])
            a["first"] = rec["ms"][0]
    else:
        a["mode"] = " ".join(rec["diagnostic"])
        if rec["hot"]["ms"]:
            a.update(
                ms=statistics.median(rec["hot"]["ms"]),
                first=rec["row"]["first_ms"],
                trace=statistics.median(rec["hot"]["trace"]),
                denoise=statistics.median(rec["hot"]["denoise"]),
                avg_spp=rec["avg_spp"],
            )
    raw, pic = files(f, rec)
    if raw and ref:
        source = load(ref)
        x = np.fromfile(raw, "<f4").reshape(rec["h"], rec["w"], 3)
        linear = score(x, source)
        a.update({k: linear[k] for k in ["noise_pct", "bias_pct", "worst_pct", "nrmse_pct", "psnr"]})
        a.update(energy_pass=valid_energy(linear), reference=ten.sha(ref))
    if pic and display:
        a.update(detail(name, load(pic), load(display)))
    return a


def inspect(ticket):
    t = R / ticket
    info = ten.read(t / "ticket.json")
    assert info["head"] == ten.HEAD
    rows = []
    for req in info["completed"]:
        folder = t / req.replace(":", "-")
        if not folder.exists():
            continue
        r = []
        prev = None
        for b in (ten.BASE, info["build"]):
            f = folder / b
            rec = ten.read(f / "result.json")
            request = ten.read(f / "request.json")
            assert request["owner"] == info["pid"]
            assert ten.sha(Path(request["command"][0])) == request["binary"]
            identity = (rec["input"], rec["seed"], rec["spp"], request["flags"])
            if prev:
                assert prev == identity
            prev = identity
            a = measure(f, rec)
            a.update(binary=request["binary"], input=rec["input"], tag=folder.name)
            r.append(a)
        import filecmp

        paths = [files(folder / b, ten.read(folder / b / "result.json")) for b in (ten.BASE, info["build"])]
        for k, (x, y) in zip(("linear", "png"), zip(*paths)):
            if x and y:
                eq = filecmp.cmp(x, y, shallow=False)
                key = "raw" if k == "linear" and not r[0].get("linear") else k
                assert eq == (r[0][key] == r[1][key])
                for a in r:
                    a["same_" + k] = eq
        for a in r:
            a.update(
                same_raw=r[0]["raw"] == r[1]["raw"], same_png=r[0]["png"] == r[1]["png"] if a["png"] else ""
            )
            keys = [
                "scene",
                "seed",
                "build",
                "same_raw",
                "same_png",
                "avg_spp",
                "ms",
                "trace",
                "noise_pct",
                "bias_pct",
                "worst_pct",
                "PSNR",
                "subject",
                "secondary",
                "dark",
                "right",
                "reflection",
            ]
            print(
                " ".join(
                    str(round(v, 5)) if isinstance(v, float) else str(v)
                    for k in keys
                    if (v := a.get(k)) is not None
                )
            )
        rows += r
    if rows:
        keys = list(dict.fromkeys(k for row in rows for k in row))
        with (t / "metrics.csv").open("w") as fp:
            csvout = csv.DictWriter(fp, fieldnames=keys, lineterminator="\n")
            csvout.writeheader()
            csvout.writerows(rows)
    return rows


if __name__ == "__main__":
    for ticket in sys.argv[1:]:
        inspect(ticket)
