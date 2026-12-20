"""Display-referred sparkle amplitude and location. No model or oracle inputs."""

import sys
from inspect_stages import *
from scipy.ndimage import gaussian_filter


def stats(m, ref):
    y = m @ W
    t = ref @ W
    hp = lambda y: y - gaussian_filter(y, 1.1)
    z = hp(y)
    tag = y > 199.99999
    return dict(
        hf=float(z.std()),
        peak98=float(np.percentile(y, 98)),
        bright=int(tag.sum()),
        peak_hp=int((z >= 45).sum()),
        rms=float(np.mean((m - ref) ** 2) ** 0.5),
        corr=float(np.corrcoef(z.ravel(), hp(t).ravel())[0, 1]),
        column_rms=float(np.mean((y.mean(0) - t.mean(0)) ** 2) ** 0.5),
    )


def compare(folder):
    root6 = base.parent / "vol6/final"
    tab = []
    for (n, i), (x, y, w, h) in glass.items():
        if n != "perfume":
            continue
        image = f"{i-1:03d}.png"
        d = root / "hero" / key(n, i)
        ref = patch(d / "reference-2048.png", x, y, w, h)
        for tag, p in [
            ("cycles", d / "reference-2048.png"),
            ("A", d / "reference-1024.png"),
            ("B", d / "holdout.png"),
            ("R6", root6 / n / image),
            ("R7", folder / n / image),
        ]:
            if not p.exists():
                continue
            m = patch(p, x, y, w, h)
            r = dict(scene=n, frame=i, x=x, y=y, w=w, h=h, version=tag, **stats(m, ref))
            tab.append(r)
            print(
                i,
                tag,
                *[
                    round(float(r[k]), 2)
                    for k in ["hf", "peak98", "bright", "peak_hp", "rms", "corr", "column_rms"]
                ],
            )
    table(folder / "spark.csv", tab)


if __name__ == "__main__":
    compare(base / sys.argv[1])
