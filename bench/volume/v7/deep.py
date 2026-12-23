"""A second seed series, separate from the retained R6 regression samples."""

import sys, numpy as np
from slot import base, dispatch
from evidence import table
from references import root, key
from pathlib import Path


def run(tag):
    d = base / tag
    folder = d / "deep"
    folder.mkdir(exist_ok=True)
    jobs = []
    seeds = [1237 + 3343 * j for j in range(4, 20)]
    for n, x, y in [("perfume", 696, 384), ("crescent", 792, 732)]:
        src = base.parent / "vol5/edition" / n / "035.nb"
        for seed in seeds:
            out = folder / f"{n}-{x}-{seed}"
            if not out.with_suffix(".aov").exists():
                jobs.append((src, out, 512, seed, x - 26, y - 26, 64, 64))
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
        print("window probe", len(jobs), cost, flush=True)
    rows = []
    for n, x, y in [("perfume", 696, 384), ("crescent", 792, 732)]:
        hero = root / "hero" / key(n, 36)

        def read(f):
            assert tuple(np.fromfile(f, np.uint32, count=2)) == (64, 64)
            return (
                np.memmap(f, "<f4", "r", offset=8, shape=(64, 64, 3))[26:38, 26:38]
                .astype(float)
                .mean((0, 1))
            )

        a = np.array([read(folder / f"{n}-{x}-{s}.aov") for s in seeds])
        b = np.array(
            [
                np.load(f, mmap_mode="r")[::-1][y : y + 12, x : x + 12].astype(float).mean((0, 1))
                for f in sorted(hero.glob("sample*.npy"))
            ]
        )
        assert len(b) == 8
        for label, v in [(tag, a), ("cycles", b)]:
            m = v.mean(0)
            e = v.std(0, ddof=1) / len(v) ** 0.5
            err = 100 * (m / b.mean(0) - 1)
            print(n, x, label, m.round(6), e.round(5), err.round(3))
            for j, c in enumerate("rgb"):
                rows.append(
                    dict(
                        scene=n,
                        x=x,
                        y=y,
                        renderer=label,
                        channel=c,
                        mean=m[j],
                        stderr=e[j],
                        bias_pct=err[j],
                        means=" ".join(str(k) for k in v[:, j]),
                    )
                )
    table(folder / "energy.csv", rows)


if __name__ == "__main__":
    run(sys.argv[1])
