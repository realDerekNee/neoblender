"""Compare the exact same four independent 512-spp linear windows as R6."""

import sys, numpy as np
from pathlib import Path
from slot import base, dispatch
from evidence import table
from references import root, key

points = [("perfume", 696, 384), ("crescent", 792, 732), ("rose_feet", 1320, 852), ("perfume", 989, 547)]
seeds = [1237 + 3343 * j for j in range(4)]


def run(tag):
    d = base / tag
    folder = d / "windows"
    folder.mkdir(exist_ok=True)
    jobs = []
    for n, x, y in points:
        src = base.parent / "vol5/edition" / n / "035.nb"
        for seed in seeds:
            out = folder / f"{n}-{x}-{seed}"
            if not out.with_suffix(".aov").exists():
                jobs.append((src, out, 512, seed, x - 58, y - 58, 128, 128))
    if jobs:
        manifest = folder / "jobs.txt"
        manifest.write_text("".join(" ".join(map(str, j)) + "\n" for j in jobs))
        exe = next(d.glob("neoblender_render-*"))
        data, cost = dispatch(
            [exe, "volume_probe", "--ignored", "--test-threads=1", "--nocapture"],
            folder / "driver.log",
            test=True,
            NB_DUMP_AOV=str(folder / "work"),
            NB_VOLUME_PROBE=str(manifest),
            DENOISE="1",
        )
        assert data.count("PROBE ") == len(jobs)
        print("window probe", len(jobs), cost)

    def read(f):
        assert tuple(np.fromfile(f, np.uint32, count=2)) == (128, 128)
        return (
            np.memmap(f, "<f4", "r", offset=8, shape=(128, 128, 3))[58:70, 58:70].astype(float).mean((0, 1))
        )

    rows = []
    for n, x, y in points:
        hero = root / "hero" / key(n, 36)
        values = {tag: [read(folder / f"{n}-{x}-{s}.aov") for s in seeds]}
        if x != 989:
            old = base.parent / "vol6/final/raw" / n
            values["r6"] = [read(old / f"series-{j}.aov") for j in range(4)]
        paths = sorted(hero.glob("sample*.npy"))
        assert len(paths) == 8, (n, paths)
        values["cycles"] = [
            np.load(p, mmap_mode="r")[::-1][y : y + 12, x : x + 12].astype(float).mean((0, 1))
            for p in paths
        ]
        ref = np.mean(values["cycles"], axis=0)
        for label, v in values.items():
            mean = np.mean(v, axis=0)
            se = np.std(v, axis=0, ddof=1) / len(v) ** 0.5
            error = 100 * (mean / ref - 1)
            print(n, x, label, mean.round(6), se.round(5), error.round(3))
            for j, c in enumerate("rgb"):
                rows.append(
                    dict(
                        scene=n,
                        x=x,
                        y=y,
                        renderer=label,
                        channel=c,
                        mean=mean[j],
                        stderr=se[j],
                        bias_pct=error[j],
                        means=" ".join(str(a[j]) for a in v),
                    )
                )
    table(folder / "energy.csv", rows)


if __name__ == "__main__":
    run(sys.argv[1])
