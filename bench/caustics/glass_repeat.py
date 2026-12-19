"""Separate seed-to-seed variation from effects that persist across independent samples."""

from itertools import combinations

import numpy as np
from glass_report import base, candidate, configs, folder, get, out, read, regions, size
from glass_sheets import render
from scipy.ndimage import gaussian_filter
from score import csvfile, load, roi


def difference(a, b):
    d = np.abs(np.rint(a * 255) - np.rint(b * 255))
    return {
        "changed_channels_pct": round(100 * np.mean(d > 0), 6),
        "p999": int(np.quantile(d, 0.999)),
        "max": int(d.max()),
    }


def check_builds():
    metrics = []
    for name, (_, tol) in configs.items():
        w = size(name)[0]
        path = base / str(w) / name
        rows = read(path)
        tag = candidate(name, w)
        ref = get(rows, tag)
        picks = [("原路径", f"original-fdc-3072-{tol}-42-1"), ("计时版", tag)]
        if name in ("ring", "whisky"):
            picks = [("原路径", picks[0][1])]
        for version in ("ship", "st10", "st11"):
            alt = tag.split("-")[0] + f"-{version}-3072-{tol}-42-2"
            if not any(r["tag"] == alt for r in rows):
                continue
            curr = get(rows, alt)
            metrics.append(
                dict(
                    scene=name,
                    w=w,
                    version=version,
                    tag=alt,
                    reference=tag,
                    first=curr["first"],
                    warm=curr["warm"],
                    reference_first=ref["first"],
                    reference_warm=ref["warm"],
                    **difference(load(out / ref["png"]), load(out / curr["png"])),
                )
            )
            picks.append(({"ship": "提交版", "st10": "光源排除球", "st11": "排除球与分块"}[version], alt))
        if len(picks) >= 3 and any(r["tag"] == picks[0][1] for r in rows):
            render(name, w, "builds", picks, False)
    csvfile(base / "builds.csv", metrics)


def seed_check():
    summary = []
    for name, tol in (("ring", 6), ("water", 5)):
        w = size(name)[0]
        path = base / str(w) / name
        rows = read(path)
        method = candidate(name, w).split("-")[0]
        tags = [method + f"-p5-3072-{tol}-{seed}-2" for seed in (42, 171, 353 if name == "water" else 8107)]
        if not all(any(r["tag"] == t for r in rows) for t in tags):
            continue
        trials = [get(rows, tag) for tag in tags]
        print(name, "seeds", [t["first"] for t in trials], flush=True)
        ctrl = f"original-fdc-3072-{tol}-42-1"
        if any(r["tag"] == ctrl for r in rows):
            render(
                name,
                w,
                "seeds",
                [("原路径", ctrl), *((f"种子 {t['seed']}", t["tag"]) for t in trials)],
                False,
            )

        def y(p):
            return load(p).astype(np.float64) @ np.asarray([0.2126, 0.7152, 0.0722]) * 255

        a, b = [y(folder(name, w) / (key + ".png")) for key in "AB"]
        frames = np.array([y(out / r["png"]) for r in trials])
        assert len({im.tobytes() for im in frames}) == 3
        for sigma in (0, 1.5):
            r = gaussian_filter(a, sigma)
            s = gaussian_filter(b, sigma)
            stack = gaussian_filter(frames, (0, sigma, sigma))
            for zone, box in zip(("subject", "receiver"), regions(name, w)):
                area = roi(box)
                # Cross residuals against disjoint Cycles halves and
                # distinct Neo seeds. This is a signed estimator for
                # mean square bias, not a bound on individual pixels.
                persistent = np.mean(
                    [((i - r) * (j - s) + (j - r) * (i - s))[area] / 2 for i, j in combinations(stack, 2)]
                )
                summary.append(
                    {
                        "scene": name,
                        "w": w,
                        "method": method,
                        "threshold": tol / 1000,
                        "region": zone,
                        "sigma": sigma,
                        "n": 3,
                        "neo_rms": float(np.sqrt(stack.var(axis=0, ddof=1)[area].mean())),
                        "cycles8192_rms_estimate": float(np.sqrt(np.square((r - s)[area]).mean()) / 2),
                        "persistent_mse": float(persistent),
                        "persistent_rms": float(np.sqrt(persistent)) if persistent > 0 else "",
                        "median_first_ms": float(np.median([float(t["first"]) for t in trials])),
                        "median_warm_ms": float(np.median([float(t["warm"]) for t in trials])),
                    }
                )
    csvfile(base / "seeds.csv", summary)


if __name__ == "__main__":
    check_builds()
    seed_check()
