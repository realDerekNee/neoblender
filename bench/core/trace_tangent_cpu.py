"""Screen short queues and guide-based tangential variance reduction on CPU tapes."""

import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from paired_pacing import save
from product_linear import image
from trace_allocate import pilot, run_single
from trace_closeup import stat
from trace_halo import SEEDS, boundary
from trace_prefix import FOLDER, H, W, filter_frame, read


def sample(root, s, stops):
    t = read(s)
    v = pilot(t[1][1])
    ch = boundary(t[1][1], v, 8)
    guided = [v[0] & (ch == 0), *v[1:]]
    dest = FOLDER / f"s{s}"
    for k, e in stops:
        path = dest / f"short{k}-{e:.3f}.npz"
        if path.exists():
            continue
        f, c, w = run_single(t, guided, k, 0.007, 0.14, e, "flat4")
        with TemporaryDirectory(dir=dest) as td:
            pic, width = filter_frame(Path(td), f)
        assert pic is not None
        np.savez(
            path,
            den=pic.astype("<f4"),
            guide=f.reshape(3, H, W, 3),
            width=width,
            counts=c.reshape(H, W),
            live=w,
        )
        print(s, k, e, round(c.mean(), 3), width, w, flush=True)


def get(s, k, e):
    return np.load(FOLDER / f"s{s}/short{k}-{e:.3f}.npz")


def analyze(root, stops):
    rows = []
    for s in SEEDS:
        ref = image(root / f"round105/cycles/phone_dark_{s}.f32", W, H).astype(float)
        for k, e in stops:
            z = get(s, k, e)
            pic = z["den"]
            m = z["counts"]
            v = pic[:, 730:800].copy()
            for radius in [0, 1, 2, 4, 8]:
                a = pic.copy()
                if radius:
                    q = sum(
                        np.roll(v, i, axis=0) for i in range(-radius, radius + 1)
                    ) / (2 * radius + 1)
                    a[12:-12, 730:800] = q[12:-12]
                bias, err = stat(a, ref)
                rows.append(
                    {
                        "seed": s,
                        "cap": k,
                        "threshold": e,
                        "spp": m.mean(),
                        "radius": radius,
                        "energy": bias,
                        "err": err,
                    }
                )
            print(s, k, e, *[round(z["err"], 3) for z in rows[-5:]], flush=True)
    d = root / "round110"
    d.mkdir(exist_ok=True)
    save(d / "bound.csv", rows)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    stops = [(128, 0.09), (96, 0.09), (64, 0.085), (48, 0.08), (64, 0.1), (48, 0.1)]
    for s in SEEDS:
        sample(root, s, stops)
    analyze(root, stops)
