"""Compare contributions ending at a phase vs the remaining paths.
The visibility control is applied to a RAM copy before rendering in Cycles.
The Neo renderer integrates that exact emitter term by distance NEE; remove
it in post only from the event accounting, never from a delivered frame.
"""

from controls import batch
from run12 import *
from intervals import load, save, contrast, PARTS
from routes import cycles, matrix, out
from measure import pieces
import numpy as np


def run_mask(r):
    jobs = [
        [36, 796, 707, 32, 32, 1024, s, refs / f"scatter-off-{s}.npz"]
        for s in (141211 + 1193 * i for i in range(32))
    ]
    reference("cy-scatter-off", jobs, runner=r, control="scatter-off")


def evaluate():
    rows = []
    for name in ["fresh", "scatter-off"]:
        paths = sorted(refs.glob(name + "-*.npz"))
        assert len(paths) == 32
        rows += cycles(paths, name, np.s_[10:22, 10:22])
        if name == "scatter-off":
            m = max(np.max(abs(pieces(np.load(f))[2]["Volume Direct"])) for f in paths)
            print("masked Cycles volume direct maximum", m)
            assert m < 1e-6
    labels = ["phase", "remaining", "all"]
    p0 = matrix(rows, "fresh")
    p1 = matrix(rows, "scatter-off")
    n0, n1 = [], []
    for f in sorted((root / "clean-stock").glob("n-*.events.csv")):
        a, b = np.zeros(4), np.zeros(4)
        for r in load(f):
            i = int(r["branch"])
            v = float(r["R"])
            a[i] += v
            if r["event"] != "in_scatter":
                b[i] += v
        for v in [a, b]:
            v[-1] = v[:3].sum()
        n0.append(a)
        n1.append(b)
    n0, n1 = np.array(n0), np.array(n1)
    assert n0.shape == p0.shape == (32, 4)
    stats = []
    raw = []
    for label, n, b in zip(labels, [n0 - n1, n1, n0], [p0 - p1, p1, p0]):
        stats += contrast(n, b, label)
        for engine, m, first, step in [("neo", n, 61001, 1031), ("cycles", b, 141211, 1193)]:
            for i, v in enumerate(m):
                raw.append(dict(engine=engine, seed=first + step * i, mask=label, **dict(zip(PARTS, v))))
    save(out / "mask-ci.csv", stats)
    save(out / "mask-seeds.csv", raw)


if __name__ == "__main__":
    if sys.argv[1] == "score":
        evaluate()
    else:
        with ticket("visibility", 145) as run:
            batch("mute-key", run)
            batch("no-outer", run)
            run_mask(run)
        evaluate()
