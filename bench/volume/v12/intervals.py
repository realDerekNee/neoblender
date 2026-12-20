"""Independent-seed comparisons. The sampling unit is one complete seed/window."""

from pathlib import Path
import sys, csv
import numpy as np
from scipy.stats import t

PARTS = ["volume+diffuse", "glossy", "transmission", "all"]


def load(p):
    with Path(p).open(newline="") as f:
        return list(csv.DictReader(f))


def save(p, rows):
    with Path(p).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def welch(a, b=None):
    a = np.asarray(a, dtype=float)
    v = a.var(ddof=1) / len(a)
    vv = v * v / (len(a) - 1)
    d = a.mean()
    if b is not None:
        b = np.asarray(b, dtype=float)
        v2 = b.var(ddof=1) / len(b)
        vv += v2 * v2 / (len(b) - 1)
        v += v2
        d -= b.mean()
    se = np.sqrt(v)
    df = v * v / vv if vv > 0 else np.inf
    e = t.ppf(0.975, df) * se
    return dict(delta=d, se=se, lo=d - e, hi=d + e, df=df)


def contrast(a, b, name, parts=PARTS):
    rows = []
    for key, aa, bb in zip(parts, a.T, b.T):
        rows.append(
            dict(
                experiment=name,
                component=key,
                n_A=len(a),
                n_B=len(b),
                A=aa.mean(),
                B=bb.mean(),
                **welch(aa, bb),
            )
        )
    return rows


def share(a, b, name):
    """Fieller inversion with conservative min(n-1) quantile. Unbounded if denominator uncertain."""
    m = a.mean(0) - b.mean(0)
    v = np.cov(a.T) / len(a) + np.cov(b.T) / len(b)
    k = t.ppf(0.975, min(len(a), len(b)) - 1) ** 2
    den = m[-1] ** 2 - k * v[-1, -1]
    num = m[-2] ** 2 - k * v[-2, -2]
    mix = m[-2] * m[-1] - k * v[-2, -1]
    disc = mix * mix - num * den
    bounded = den > 0 and disc >= 0
    lo, hi = ((mix - np.sqrt(disc)) / den, (mix + np.sqrt(disc)) / den) if bounded else ("", "")
    return dict(experiment=name, ratio=m[-2] / m[-1], bounded=bounded, low=lo, high=hi, cov=v[-2, -1])


def group(data, k, v, part, chan):
    d = {}
    for row in data:
        if k(row) != v:
            continue
        d.setdefault(int(row["seed"]), {})[row[part]] = float(row[chan])
    a = np.array([[d[i][key] for key in PARTS] for i in sorted(d)])
    assert np.allclose(a[:, :3].sum(1), a[:, 3])
    return a


def prior(source, dest):
    data = load(source / "paths.csv")
    clamp = [r for r in load(source / "bottle-seeds.csv") if r["channel"] == "R"]
    rows = []
    ratios = []
    for n in (512, 80):
        for which in ("original", "capped", "uncapped", "change"):
            if which == "original":
                get = lambda engine, s: group(
                    data, lambda r: (r["build"], int(r["spp"])), (engine, s), "branch", "R"
                )
            else:
                get = lambda engine, s: group(
                    clamp, lambda r: (r["engine"], int(r["spp"])), (engine, s), "part", which
                )
            a, b = get("line", n), get("cycles", 2048)
            name = f"R10_{n}_{which}"
            rows.extend(contrast(a, b, name))
            if which == "original":
                ratios.append(share(a, b, name))
    save(dest / "r10-red.csv", rows)
    save(dest / "r10-share.csv", ratios)


if __name__ == "__main__":
    prior(Path(sys.argv[1]), Path(sys.argv[2]))
