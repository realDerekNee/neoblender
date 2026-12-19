"""Oracle upper bound at a fixed per-frame 40x40 replacement budget. Never used by the renderer."""

import sys
import csv
from pathlib import Path
import numpy as np

here = Path(__file__).resolve().parent
p = here.parent
sys.path.insert(0, str(p))
from grade11 import g, q, keys, read  # noqa: E402


def upper(k):
    refs = q.reference_reader(k, True)
    n = 27 * 48
    metric = {}
    # For a fixed number of non-overlapping equal-size blocks, replacing
    # the largest positive SSE differences maximizes each frame's PSNR.
    for i, (a, c) in enumerate(
        zip(g.frames(p / f"{k}-64.mp4"), g.frames(p / f"{k}-proposal.mp4"), strict=True)
    ):
        if i not in refs:
            continue

        def sse(x):
            d = (x.astype("i4") - refs[i]) ** 2
            return d.reshape(27, 40, 48, 40, 3).sum(axis=(1, 3, 4), dtype="i8").ravel()

        stock, raw = sse(a), sse(c)
        gain = np.sort(np.maximum(raw - stock, 0))[::-1]
        remaining = raw.sum() - np.r_[0, np.cumsum(gain)]
        metric[i] = 10 * np.log10(stock.sum() / remaining)

    def average(group):
        return np.mean([v for i, v in metric.items() if g.labels[i] == group], 0)

    main = average("main")
    extra = average("extra")
    least = int(np.nonzero(np.minimum(main, extra) >= -0.30)[0][0])
    stock = read(k + "-64")
    proposal = read(k)
    control_s = stock["wall"] - stock["discount"]
    for b in sorted(set([0, 12, 25, 64, 129, 324, least])):
        f = b / n
        yield dict(
            scene=k,
            tiles=b,
            percent=100 * f,
            minimum_tiles=least,
            delta_main_db=main[b],
            delta_extra_db=extra[b],
            psnr_pass=int(min(main[b], extra[b]) >= -0.30),
            linear_ideal_at_measured_rate=1 / (proposal["decision_s"] / control_s + f),
            linear_ideal_at_20x=1 / (0.05 + f),
            candidate_x_required_for_10x=1 / (0.10 - f) if f < 0.10 else "unattainable",
        )


def execute():
    records = []
    for k in keys:
        records.extend(upper(k))
        print(k, records[-1]["minimum_tiles"], flush=True)
    with (here / "ceilings.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(records)


if __name__ == "__main__":
    execute()
