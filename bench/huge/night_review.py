"""Account for every R2 native-only night flag without replacing either input."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from audit import ROOT, halves, hdr, isolated
from scipy.ndimage import convolve, median_filter
from scipy.stats import t as student
from score import read

NEW = ((15107, 30259, 47623, 62053), (81233, 85381, 95603, 104729))


def thresholds(frame):
    light = frame.mean(2)
    neighborhood = 8 * median_filter(light, 3)
    limit = 2 * light.mean()
    peaks = (light > limit) & (light > 1e-4) & (light > neighborhood)
    count = convolve(peaks.astype(int), np.ones((3, 3), int), mode="constant")
    mask = peaks & (count == 1)
    if not np.array_equal(mask, isolated(frame)):
        raise ValueError("flag disagreement")
    return light, neighborhood, limit, count, mask


def explain(value, local, cutoff, count):
    if value <= 1e-4:
        return "floor"
    if value <= cutoff and value <= local:
        return "both"
    if value <= cutoff:
        return "global"
    if value <= local:
        return "local"
    return "neighbor" if count > 1 else "flag"


def independent(backend, x, y):
    acc = 0
    luminance = []
    masks = []
    for g, keys in enumerate(NEW):
        folder = ROOT / f"r3night{g}" / "night" / backend
        data = read(folder)
        if (
            not data["audit"]
            or data["filtered"]
            or data["sweep"] != [[1024, k, 1] for k in keys]
        ):
            raise ValueError("wrong validation set")
        if (
            backend == "cycles"
            and data["settings"] != read(ROOT / "r2raw/night/cycles")["settings"]
        ):
            raise ValueError("transport mismatch")
        for k in keys:
            a = hdr(folder / f"{backend[0]}1024-{k}.rgb")
            acc = acc + a
            luminance.append(a[y, x].mean(1))
            masks.append(isolated(a)[y, x])
    return acc / len(luminance), np.array(luminance), np.sum(masks, axis=0)


def report(folder):
    a = sum(halves(ROOT / "r2check/night/neo", "n", "rgb")) / 2
    b = sum(halves(ROOT / "r2ref/night/cycles", "c", "rgb")) / 2
    an, ac = thresholds(a), thresholds(b)
    y, x = np.where(an[-1] & ~ac[-1])
    states = [
        explain(ac[0][j, i], ac[1][j, i], ac[2], ac[3][j, i]) for j, i in zip(y, x)
    ]
    primary = np.genfromtxt(folder / "primary.csv", delimiter=",", names=True)
    if not (np.array_equal(x, primary["x"]) and np.array_equal(y, primary["y"])):
        raise ValueError("coordinate mismatch")
    n, sn, mn = independent("neo", x, y)
    c, sc, mc = independent("cycles", x, y)
    tn, tc = thresholds(n), thresholds(c)
    a8, b8 = tn[-1][y, x], tc[-1][y, x]
    # Common seed numbers, distinct samplers. Pair by seed to allow covariance.
    delta = sn - sc
    avg = delta.mean(0)
    err = delta.std(0, ddof=1) / np.sqrt(len(delta))
    p = student.sf(abs(avg) / np.maximum(err, 1e-15), len(delta) - 1) * 2
    corrected = np.minimum(1, p * len(x))
    oldrel = an[0][y, x] / ac[0][y, x] - 1
    newrel = tn[0][y, x] / tc[0][y, x] - 1
    em = primary["primary_emission"]
    counts = {s: states.count(s) for s in sorted(set(states))}
    report = {
        "n0": int(an[-1].sum()),
        "c0": int(ac[-1].sum()),
        "common": int((an[-1] & ac[-1]).sum()),
        "original": len(x),
        "reasons": counts,
        "n8": int(tn[-1].sum()),
        "c8": int(tc[-1].sum()),
        "both8": int((a8 & b8).sum()),
        "none8": int((~a8 & ~b8).sum()),
        "neo8": int((a8 & ~b8).sum()),
        "cycles8": int((~a8 & b8).sum()),
        "windows": int(
            ((primary["dominant_mesh"] >= 33) & (primary["dominant_mesh"] <= 48)).sum()
        ),
        "lamps": int((primary["dominant_mesh"] == 49).sum()),
        "threshold_neo": an[2],
        "threshold_cycles": ac[2],
        "min_coverage": primary["coverage"].min(),
        "max_grid_change": float(abs(em - primary["half_grid_emission"]).max()),
        "min_emission_share": float(np.min(em / tc[0][y, x])),
        "all_positive": int((em > 0).sum()),
        "nominal": int((p < 0.05).sum()),
        "significant": int((corrected < 0.05).sum()),
        "min_adjusted": corrected.min(),
        "old_pct": 100 * np.percentile(abs(oldrel), [50, 95, 100]),
        "new_pct": 100 * np.percentile(abs(newrel), [50, 95, 100]),
        "old_mean": 100 * (an[0][y, x].sum() / ac[0][y, x].sum() - 1),
        "new_mean": 100 * (tn[0][y, x].sum() / tc[0][y, x].sum() - 1),
        "min_cycles_fraction": float((ac[0][y, x] / an[0][y, x]).min()),
        "any_changes": int(((mn > 0) & (mn < 8) | (mc > 0) & (mc < 8)).sum()),
    }
    with (folder / "night-227.csv").open("w") as f:
        w = csv.writer(f)
        head = [
            "x",
            "y",
            "reason",
            "mesh",
            "coverage",
            "primary",
            "neo512",
            "cycles512",
            "neo_local8",
            "cycles_local8",
            "neo_count",
            "cycles_count",
            "neo8192",
            "cycles8192",
            "neo_flag8192",
            "cycles_flag8192",
            "neo_votes",
            "cycles_votes",
            "old_delta_pct",
            "new_delta_pct",
            "mean_diff",
            "std_error",
            "paired_p",
            "bonferroni_p",
        ]
        w.writerow(
            head
            + [
                f"{side}_{k}"
                for side in ["neo", "cycles"]
                for group in NEW
                for k in group
            ]
        )
        for i, (j, k) in enumerate(zip(y, x)):
            w.writerow(
                [
                    k,
                    j,
                    states[i],
                    int(primary["dominant_mesh"][i]),
                    primary["coverage"][i],
                    em[i],
                    an[0][j, k],
                    ac[0][j, k],
                    an[1][j, k],
                    ac[1][j, k],
                    an[3][j, k],
                    ac[3][j, k],
                    tn[0][j, k],
                    tc[0][j, k],
                    int(a8[i]),
                    int(b8[i]),
                    mn[i],
                    mc[i],
                    100 * oldrel[i],
                    100 * newrel[i],
                    avg[i],
                    err[i],
                    p[i],
                    corrected[i],
                    *sn[:, i],
                    *sc[:, i],
                ]
            )
    for k in ("old_pct", "new_pct"):
        report[k] = report[k].tolist()
    text = json.dumps(report, indent=2, allow_nan=False)
    (folder / "night.json").write_text(text)
    print(text)
    for name, image in [("n", n), ("c", c)]:
        image.astype("<f4").tofile(ROOT / "r3" / (name + "8192.rgb"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    report(parser.parse_args().folder)
