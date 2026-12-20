"""Compare actual, unfiltered captures against independent, linear-averaged references."""

import argparse
import json
import math
from pathlib import Path
from statistics import median

import numpy as np
from scipy.ndimage import convolve, median_filter, uniform_filter
from score import ROOT, passed, quality, read, rgb

SEEDS = (17431, 69061, 91387)
HALVES = (233, 9941)
SIZE = (1080, 1920, 3)
SCENES = ("night", "marble", "hair", "groom", "bundles", "studio", "gallery")
ROIS = {
    "night": (688, 165, 1296, 918),
    "marble": (822, 228, 1366, 843),
    "studio": (630, 352, 1283, 774),
    "bundles": (630, 352, 1283, 774),
    "groom": (630, 352, 1283, 774),
    "hair": (630, 352, 1283, 774),
    "gallery": (530, 378, 1390, 742),
}


def hdr(path):
    im = np.fromfile(path, "<f4").reshape(SIZE).astype(np.float64)
    if not np.isfinite(im).all():
        raise ValueError(f"nonfinite RGB in {path}")
    return im


def isolated(im):
    l = im.mean(2)
    peaks = (l > 1e-4) & (l > 2 * l.mean()) & (l > 8 * median_filter(l, 3))
    count = convolve(peaks.astype("u1"), np.ones((3, 3), "u1"), mode="constant")
    return peaks & (count == 1)


def anomalies(im):
    return {
        "negative": int((im < -1.0e-6).sum()),
        "nonfinite": int((~np.isfinite(im)).sum()),
        "isolated": int(isolated(im).sum()),
    }


def recurring(im, reference):
    bright = isolated(im)
    # Diagnostic only, retain every flag even when supported by the other engine.
    flagged = isolated(reference)
    x = im.mean(2)
    y = reference.mean(2)
    return {
        "count": int(bright.sum()),
        "same_pixel": int((bright & flagged).sum()),
        "supported": int((bright & (y >= 0.5 * x)).sum()),
    }


def linear(a, b):
    h, w, _ = a.shape

    def grid(x):
        return x.reshape(4, h // 4, 4, w // 4, 3).mean((1, 3, 4))

    if a.shape != b.shape or not (
        np.isfinite(a).all() and np.isfinite(b).all() and np.all(grid(b) > 0)
    ):
        raise ValueError("invalid physical comparison")
    signed = float(100 * (a.mean() / b.mean() - 1))
    channel = 100 * (a.mean((0, 1)) / b.mean((0, 1)) - 1)
    blocks = 100 * (grid(a) / grid(b) - 1)
    nrmse = 100 * math.sqrt(np.sum((a - b) ** 2) / np.sum(b**2))
    ok = (
        abs(signed) <= 2
        and abs(channel).max() <= 3
        and nrmse <= 6
        and abs(blocks).max() <= 6
    )
    return {
        "signed": signed,
        "channels": channel.tolist(),
        "worst_channel": float(abs(channel).max()),
        "nrmse": nrmse,
        "blocks": blocks.tolist(),
        "worst_block": float(abs(blocks).max()),
        "passed": bool(ok),
    }


def cross(im, a, b):
    if a.shape != b.shape or im.shape != a.shape or im.size == 0:
        raise ValueError("reference mismatch")
    return float(((im - a) * (im - b)).mean() * 255**2)


def gate(q, baseline, err, ce):
    return bool(
        passed(q, baseline)
        and np.isfinite(baseline).all()
        and 0 < err <= ce
        and math.isfinite(ce)
    )


def region(x, scene):
    l, t, r, b = ROIS[scene]
    return x[t:b, l:r]


def low(x, y, scene):
    # The box is a diagnostic of residuals only. Neither input is modified.
    return float(
        255 * np.sqrt(np.mean(uniform_filter(region(x - y, scene), (9, 9, 1)) ** 2))
    )


def halves(folder, engine, ext):
    load = hdr if ext == "rgb" else rgb
    return [load(folder / f"{engine}256-{k}.{ext}") for k in HALVES]


def measurements(folder):
    rec = read(folder)
    if (
        not rec["audit"]
        or (rec["w"], rec["h"]) != (1920, 1080)
        or rec.get("filtered")
        or rec.get("oidn")
    ):
        raise ValueError("unexpected render mode")
    picks = [r for r in rec["rows"] if r["samples"] == 32]
    if [(p["seed"], len(p["ms"])) for p in picks] != [(s, 4) for s in SEEDS] or rec[
        "rows"
    ][0] != picks[0]:
        raise ValueError("expected 3 independent 32-spp trials, each repeated 4 times")
    if any(not math.isfinite(t) or t <= 0 for r in picks for t in r["ms"]):
        raise ValueError("invalid elapsed time")
    warm = [median(p["ms"][1:]) for p in picks]
    first = picks[0]["ms"][0]
    return {
        "prepare": rec["prep_ms"],
        "initial": first,
        "first": rec["prep_ms"] + first,
        "steady": median(warm),
        "by_seed": warm,
    }


def compare(scene, c, n, rc, rn, probe):
    manifest = json.loads((ROOT / scene / "scene.json").read_text())
    depth, diffuse = manifest.get("limits", [1, 1])
    expected = {
        "max_bounces": depth,
        "diffuse_bounces": diffuse,
        "pixel_filter_type": "BOX",
        "filter_width": 1,
        "light_sampling_threshold": 0,
        "min_light_bounces": 9,
        "use_adaptive_sampling": False,
        "use_denoising": False,
        "sample_clamp_direct": 0,
        "sample_clamp_indirect": 0,
        "blur_glossy": 0,
    }
    if "limits" in manifest:
        expected.update(glossy_bounces=depth, transmission_bounces=depth)
    for path in {c, rc, n, rn, probe}:
        rec = read(path)
        if (
            rec["scene"] != scene
            or not rec["audit"]
            or rec["filtered"]
            or rec["oidn"]
            or (rec["w"], rec["h"]) != (1920, 1080)
        ):
            raise ValueError(f"mismatched input {path}")
        if path in (c, rc, probe):
            if rec["backend"] != "cycles" or any(
                rec["settings"][k] != v for k, v in expected.items()
            ):
                raise ValueError(f"Cycles transport mismatch {path}")
            if not math.isclose(
                rec.get("near", 0.1), manifest.get("near", 0.1), rel_tol=1e-6
            ):
                raise ValueError("camera mismatch")
        elif rec["backend"] != "neo" or not rec["precompiled"]:
            raise ValueError(f"unexpected native path {path}")
        if path in (rc, rn):
            seeds = [row["seed"] for row in rec["rows"] if row["samples"] == 256]
            if seeds != list(HALVES) or set(seeds).intersection(SEEDS):
                raise ValueError("reference not independent")
    if (
        not read(c)["clean"]
        or read(probe)["clean"]
        or read(probe)["rows"][0]["samples"] != 32
    ):
        raise ValueError(
            "require uninstrumented Cycles timing and 32-sample resource probe"
        )
    cref, nref = rgb(rc / "c512.png"), rgb(rn / "n512.png")
    ac, bc = halves(rc, "c", "png")
    an, bn = halves(rn, "n", "png")
    a, b = halves(rc, "c", "rgb")
    ca = (a + b) / 2
    spread = linear(a, b)
    del a, b
    na = sum(halves(rn, "n", "rgb")) / 2
    bias = linear(na, ca)
    biases = {"neo": anomalies(na), "cycles": anomalies(ca)}
    repeat = recurring(na, ca)
    quality_all = []
    for seed in SEEDS:
        cy, ne = rgb(c / f"c32-{seed}.png"), rgb(n / f"n32-{seed}.png")
        hc, hn = hdr(c / f"c32-{seed}.rgb"), hdr(n / f"n32-{seed}.rgb")
        bench, own, common = quality(cy, cref), quality(ne, nref), quality(ne, cref)
        ec, eo, ex = cross(cy, ac, bc), cross(ne, an, bn), cross(ne, ac, bc)
        local_c, local_n = (
            quality(region(x, scene), region(cref, scene)).tolist() for x in [cy, ne]
        )
        local_own = quality(region(ne, scene), region(nref, scene))
        local_pass = passed(local_own, np.array(local_c)) and passed(
            np.array(local_n), np.array(local_c)
        )
        quality_all.append(
            {
                "seed": seed,
                "baseline": bench.tolist(),
                "own": own.tolist(),
                "common": common.tolist(),
                "split": [ec, eo, ex],
                "low": [low(cy, cref, scene), low(ne, cref, scene)],
                "local": [local_c, local_n],
                "local_own": local_own.tolist(),
                "local_pass": local_pass,
                "own_pass": gate(own, bench, eo, ec),
                "common_pass": gate(common, bench, ex, ec),
                "repeat": recurring(hn, ca),
                "sanity": [anomalies(hc), anomalies(hn)],
                "linear": [linear(hc, ca), linear(hn, ca)],
            }
        )
        print(
            scene,
            seed,
            "C/Nself/Ncommon",
            *(v.round(5) for v in (bench, own, common)),
            "cross",
            np.round([ec, eo, ex], 3),
            "low",
            np.round(quality_all[-1]["low"], 3),
            quality_all[-1]["sanity"],
            flush=True,
        )

    def resource(f):
        record = read(f)
        return {k: record[k] for k in ["footprint", "metal", "bvh_ms", "window_ms"]}

    perf = [measurements(c), measurements(n)]
    resources = [resource(probe), resource(n)]
    speed = {k: perf[0][k] / perf[1][k] for k in ["steady", "first"]}
    cost = all(
        resources[1][k] <= resources[0][k] for k in ["footprint", "metal", "bvh_ms"]
    )
    match = bias["passed"] and all(
        r["own_pass"] and r["common_pass"] for r in quality_all
    )
    if scene in ("hair", "groom", "studio", "bundles"):
        match = match and all(r["local_pass"] for r in quality_all)
    clean = not any(biases["neo"].values()) and all(
        not any(r["sanity"][1].values()) for r in quality_all
    )
    print(
        scene,
        "linear",
        *(
            round(bias[k], 4)
            for k in ["signed", "worst_channel", "nrmse", "worst_block"]
        ),
        biases,
        speed,
        "quality",
        match,
        "resources",
        cost,
        "clean",
        clean,
        flush=True,
    )
    return {
        "scene": scene,
        "trials": quality_all,
        "roi": ROIS[scene],
        "bias": bias,
        "reference_sanity": biases,
        "repeat": repeat,
        "split_reference": spread,
        "resources": resources,
        "timing": perf,
        "ratio": speed,
        "resources_pass": cost,
        "matched": match,
        "clean": clean,
        "equivalent_speed": {k: cost and match and v >= 3 for k, v in speed.items()},
        "verified": {k: cost and match and clean and v >= 3 for k, v in speed.items()},
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("scene", choices=SCENES)
    p.add_argument("--native", default="r2check")
    p.add_argument("--reference")
    p.add_argument("--cycles", default="r2raw")
    p.add_argument("--cref", default="r2ref")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    scene = args.scene
    c = ROOT / args.cycles / scene / "cycles"
    n = ROOT / args.native / scene / "neo"
    rc = ROOT / args.cref / scene / "cycles"
    rn = ROOT / (args.reference or args.native) / scene / "neo"
    probe = ROOT / "r2probe" / scene / "cycles" if scene == "hair" else rc
    result = compare(scene, c, n, rc, rn, probe)
    (args.output or n / "audit.json").write_text(
        json.dumps(result, indent=2, allow_nan=False)
    )
