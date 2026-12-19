"""Post-hoc decoded-pixel counterfactuals. Oracle selection sees every reference, so it cannot be shipped."""

from ceilings import q, g, keys, here, p
import csv
import sys
import numpy as np
from statistics import mean

modes = ["oracle8", "oracle40", "difference8", "edge8"]


def mix(a, c, t, tag):
    block = 40 if tag == "oracle40" else 8
    if tag == "edge8":
        y = g.assess6.luma(c.astype("f"))
        score = sum(np.abs(x) for x in np.gradient(y))
    elif tag == "difference8":
        score = ((a.astype("i4") - c) ** 2).sum(2)
    else:
        score = (((c.astype("i4") - t) ** 2) - ((a.astype("i4") - t) ** 2)).sum(2)
    costs = score.reshape(1080 // block, block, 1920 // block, block).sum((1, 3))
    n = costs.size // 20
    order = np.argsort(-costs.ravel(), kind="stable")[:n]
    mask = np.zeros_like(costs, dtype=bool)
    mask.ravel()[order] = costs.ravel()[order] > 0
    sites = mask.repeat(block, 0).repeat(block, 1)
    out = c.copy()
    out[sites] = a[sites]
    return out, float(sites.mean())


def run(k):
    refs = q.reference_reader(k, True)
    original = {
        int(row["frame"]): row for row in q.table(p / (k + "-frames.csv")) if row["method"] == "base"
    }
    prev = {}
    data = {tag: [] for tag in modes}
    for i, (a, c) in enumerate(
        zip(g.frames(p / f"{k}-64.mp4"), g.frames(p / f"{k}-proposal.mp4"), strict=True)
    ):
        if i not in refs:
            continue
        for tag in modes:
            output, frac = mix(a, c, refs[i], tag)
            metrics = g.assess6.metrics(output, refs[i], k)[0]
            error = g.assess6.luma(output.astype("f")) - g.assess6.luma(refs[i].astype("f"))
            second = i - 1 in g.pairs[g.labels[i]]
            data[tag].append(
                dict(
                    frame=i,
                    area=frac,
                    psnr=metrics["psnr"],
                    ssim=metrics["ssim"],
                    tmae=g.avg(abs(error - prev[tag])) if second else None,
                    roi=g.avg(abs(error[g.box])),
                )
            )
            prev[tag] = error
    for tag, seq in data.items():
        assert len(seq) == 20
        row = dict(scene=k, selection=tag, area=mean(x["area"] for x in seq))
        passed = True
        for label in ["main", "extra", "gate"]:
            group = [
                x
                for x in seq
                if (x["frame"] in (16, 103, 229) if label == "gate" else g.labels[x["frame"]] == label)
            ]
            for metric in ["roi"] if label == "gate" else ["psnr", "ssim", "tmae"]:
                v = [x for x in group if x[metric] is not None]
                native = mean(float(original[x["frame"]][metric]) for x in v)
                test = mean(x[metric] for x in v)
                delta = test / native if metric == "tmae" else test - native
                row[label + "_" + metric] = delta
                passed &= bool(
                    {
                        "psnr": delta >= -0.30,
                        "ssim": delta >= -0.003,
                        "tmae": delta <= 1.10,
                        "roi": delta <= 0,
                    }[metric]
                )
        row["passes_numbers"] = int(passed)
        yield row


def execute(k):
    rows = list(run(k))
    with (here / f"{k}-oracle.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    for x in rows:
        print(
            x["scene"],
            x["selection"],
            x["passes_numbers"],
            round(x["main_psnr"], 5),
            round(x["gate_roi"], 5),
        )


if __name__ == "__main__":
    for key in sys.argv[1:] or keys:
        execute(key)
