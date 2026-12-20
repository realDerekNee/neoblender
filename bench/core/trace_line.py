"""CPU proxy for short, symmetric tangent filters on bright specular surfaces."""

import sys
from pathlib import Path

import numpy as np
from paired_pacing import save
from trace_tangent_cpu import SEEDS, H, W, get, image, stat


def guide(c, a, n, r, cut=0.02, bilateral=0.4):
    sel = c.max(-1) > 0.3
    sel[:r] = False
    sel[-r:] = False
    sel[:, :r] = False
    sel[:, -r:] = False
    y, x = np.where(sel)

    def norm(u):
        return abs(u).max(-1)

    def grad(dy, dx):
        return sum(
            norm(n[y + dy * u, x + dx * u] - n[y, x])
            + norm(a[y + dy * u, x + dx * u] - a[y, x])
            for u in (-1, 1)
        )

    gx = grad(0, 1)
    gy = grad(1, 0)
    vertical = gx >= gy
    ok = np.maximum(gx, gy) > 0.01
    dy = vertical.astype(int)
    dx = 1 - dy
    for j in range(1, r + 1):
        for s in (-1, 1):
            u = y + dy * j * s
            v = x + dx * j * s
            ok &= norm(n[u, v] - n[y, x]) < cut
            ok &= norm(a[u, v] - a[y, x]) < cut
            ok &= norm(c[u, v] - c[y, x]) < bilateral * (0.15 + c[y, x].max(-1))
        yield (y[ok], x[ok], dy[ok] * j, dx[ok] * j)


def apply(target, g):
    out = target.copy()
    total = target.copy()
    rows = []
    for j, (y, x, dy, dx) in enumerate(g, 1):
        total[y, x] += target[y + dy, x + dx] + target[y - dy, x - dx]
        out[y, x] = total[y, x] / (2 * j + 1)
        if j in (1, 2, 4, 7, 10):
            rows.append((j, len(x), out.copy()))
    return rows


def run(root):
    rows = []
    for s in SEEDS:
        ref = image(root / f"round105/cycles/phone_dark_{s}.f32", W, H).astype(float)
        for k, e in [(64, 0.1), (48, 0.08), (64, 0.085), (96, 0.09), (128, 0.09)]:
            z = get(s, k, e)
            pic = z["den"]
            _, a, n = z["guide"]
            for cut in [0.018, 0.075, 0.16]:
                d = apply(pic, guide(pic, a, n, 7, cut))
                for j, size, after in d:
                    bias, err = stat(after, ref)
                    rows.append(
                        {
                            "seed": s,
                            "cap": k,
                            "threshold": e,
                            "cut": cut,
                            "radius": j,
                            "size": size,
                            "energy": bias,
                            "err": err,
                        }
                    )
                print(
                    s, k, e, cut, *[round(z["err"], 3) for z in rows[-4:]], flush=True
                )
    save(root / "round110/tangent.csv", rows)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
