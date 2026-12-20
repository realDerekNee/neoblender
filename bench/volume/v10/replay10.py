"""Diagnostic only. AOV readback does not supply candidates for performance ranking."""

import subprocess as sp
from metric10 import *


def agx(x):
    p = base / "agx"
    raw = sp.check_output([p], input=x.astype("<f4", copy=False).tobytes())
    return np.frombuffer(raw, "u1").reshape(x.shape).astype("i2")


def fields(stem):
    w, h = map(int, np.fromfile(stem.with_suffix(".aov"), "<u4", count=2))
    raw = np.memmap(stem.with_suffix(".aov"), "<f4", "r", offset=8, shape=(3, h, w, 3))[0]
    clean = np.memmap(stem.with_suffix(".clean"), "<f4", "r", shape=(h, w, 3))
    samples = np.memmap(stem.with_suffix(".samples"), "<u2", "r", shape=(h, w))
    return raw, clean, samples


def summarize(n, i, stem):
    raw, clean, samples = fields(stem)
    c = load(cycles[n, i]["path"])
    truth = load(hero(n, i))
    actual = load(stem.with_suffix(".png"))
    proc = agx(clean)
    noisy = agx(raw)
    print(n, i, "spp", np.unique(samples, return_counts=True))
    for title, a in [("cycles", c), ("shot", actual), ("clean", proc), ("raw", noisy)]:
        f, g = grid(a, truth)
        m = np.unravel_index(g.argmax(), g.shape)
        print(
            title,
            np.round([(f / a.size) ** 0.5, (g[m] / (208 * 144 * 3)) ** 0.5], 4),
            int(xx[m]),
            int(yy[m]),
            {k: round(float(v), 3) for k, v in details(n, i, truth, a).items()},
        )
    for count in np.unique(samples):
        mask = samples == count
        print(count, np.round([rmse(a[mask] - truth[mask]) for a in (c, actual, proc, noisy)], 4))
    f0 = (proc - truth).astype(float)
    fg = (noisy - proc).astype(float)
    for count in np.unique(samples):
        mask = samples == count
        print(
            "fitted residual weight on independent data only for diagnosis",
            count,
            np.round(-np.mean(f0[mask] * fg[mask]) / np.mean(fg[mask] ** 2), 4),
        )


if __name__ == "__main__":
    for d in sys.argv[1:]:
        for stem in sorted((base / "captures" / d).glob("*.clean")):
            name, i = stem.stem.split("-")
            if stem.with_suffix(".samples").is_file():
                summarize(name, int(i), stem)
