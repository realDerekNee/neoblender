"""Independent repeated-seed test. The two 12px patches have 58px of padding on every side."""

from run9 import base, base8, root, align, key, slot
from pathlib import Path
from evidence import table
import sys, os, numpy as np
from inspect_stages import patch
import windows


def run(src, tag, count, step, offset=0):
    d = base / tag
    d.mkdir(exist_ok=True)
    for f in list((base / src).glob("neoblender_render-*")) + [(base / src) / "source"]:
        link = d / f.name
        if not link.exists():
            link.symlink_to(Path(os.path.relpath(f, d)))
        assert link.samefile(f)
    if step or offset:
        if step:
            os.environ["NB_GUIDE_STEP"] = str(step)
        windows.points = windows.points[1:2]
    else:
        windows.points = windows.points[:2]
    windows.seeds = [1237 + 3343 * j for j in range(offset, offset + count)]
    align("crescent")
    windows.run(tag)


def stats(tags, count, offset=0):
    results = []
    for tag in tags:
        for n, x, y in windows.points[:2]:
            d = (base8 if tag in ("pilot", "matched") else base) / tag / "windows"
            paths = [d / f"{n}-{x}-{1237+3343*j}" for j in range(offset, offset + count)]
            if not paths[0].with_suffix(".png").exists():
                continue
            h = root / "hero" / key(n, 36)
            truth = patch(h / "reference-2048.png", x, y, 12, 12)
            ref = np.load(h / "mean.npy", mmap_mode="r")[::-1][y : y + 12, x : x + 12].astype(float)
            for stage in ("aov", "clean", "png"):

                def load(f):
                    p = f.with_suffix("." + stage)
                    if stage == "png":
                        return patch(p, 58, 58, 12, 12)
                    return np.memmap(p, "<f4", "r", offset=8 if stage == "aov" else 0, shape=(128, 128, 3))[
                        58:70, 58:70
                    ].astype(float)

                data = np.stack([load(p) for p in paths])
                target = truth if stage == "png" else ref
                error = data - target
                rgb = error.mean((0, 1, 2))
                delta = error.mean((1, 2))[:, 0]
                row = dict(
                    scene=n,
                    variant=tag,
                    seeds=count,
                    stage=stage,
                    red_sd=delta.std(ddof=1),
                    pixel_sd=np.mean(data.var(0, ddof=1)) ** 0.5,
                    rmse=np.mean(error**2) ** 0.5,
                    red_min=delta.min(),
                    red_max=delta.max(),
                    red_mean=delta.mean(),
                    red_se=delta.std(ddof=1) / np.sqrt(count),
                    bias_percent_r=100 * rgb[0] / target[..., 0].mean(),
                    bias_percent_g=100 * rgb[1] / target[..., 1].mean(),
                    bias_percent_b=100 * rgb[2] / target[..., 2].mean(),
                    samples=" ".join(map(str, delta)),
                )
                results.append(row)
                print(
                    n,
                    tag,
                    stage,
                    "sd/pixel_sd/rmse/mean/percent",
                    *(
                        round(row[k], 5)
                        for k in (
                            "red_sd",
                            "pixel_sd",
                            "rmse",
                            "red_mean",
                            "bias_percent_r",
                            "bias_percent_g",
                            "bias_percent_b",
                        )
                    ),
                )
    return results


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(*sys.argv[2:4], *map(int, sys.argv[4:]))
    else:
        table(Path(sys.argv[2]), stats(sys.argv[4:], int(sys.argv[3]), int(os.environ.get("OFFSET", "0"))))
