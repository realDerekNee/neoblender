"""Pairwise decoded-frame feasibility. Neither scoring policy is a production renderer."""

from bounds import p, here, g, q, keys, tiles
import numpy as np
import csv
import sys
from statistics import mean

variants = [(z, policy) for z in (8, 4, 1) for policy in ("informed", "disagreement")]


def scores(a, c, truth):
    def norm(v, den=None):
        return v / max(float((v if den is None else den).sum(dtype="d")), 1e-15)

    def luma(x):
        return g.assess6.luma(x.astype("f")).astype("d")

    def sq(x, y):
        return ((x.astype("i4") - y) ** 2).sum(2)

    inside = np.zeros((1080, 1920), "d")
    inside[g.box] = 1
    masks = {}
    for policy in ["informed", "disagreement"]:
        gains = np.zeros_like(inside)
        old = []
        for n, (x, y) in enumerate(zip(a, c, strict=True)):
            # The disagreement control uses the native image only, never 256 spp.
            t = truth[n] if policy == "informed" else x
            sx, sy = sq(x, t), sq(y, t)
            vx, vy = luma(x) - luma(t), luma(y) - luma(t)
            ax, ay = abs(vx) * inside, abs(vy) * inside
            gains += 0.5 * norm(sy - sx, sx if policy == "informed" else sy)
            gains += 0.5 * norm(ay - ax, ax if policy == "informed" else ay)
            old.append((vx, vy))
        tx, ty = (abs(new - prev) for new, prev in zip(*old, strict=True))
        gains += norm(ty - tx, tx if policy == "informed" else ty)
        for block in (8, 4, 1):
            score = tiles(gains, block)
            budget = score.size // 20
            indices = np.argsort(-score, kind="stable")[:budget]
            choice = np.zeros_like(score, dtype=bool)
            choice[indices] = score[indices] > 0
            mask = choice.reshape(1080 // block, 1920 // block).repeat(block, 0).repeat(block, 1)
            assert mask.mean() <= 0.05
            masks[(block, policy)] = mask
    return masks


def run(k, preset=None):
    truth = q.reference_reader(k, True)
    native = {z["group"]: z for z in q.table(p / (k + "-quality.csv")) if z["method"] == "base"}
    data = {v: [] for v in variants} if preset is None else {(4, "predicted"): []}
    for i, (x, y) in enumerate(
        zip(g.frames(p / (k + "-64.mp4")), g.frames(p / (k + "-proposal.mp4")), strict=True)
    ):
        if i not in truth:
            continue
        if i - 1 not in g.pairs[g.labels[i]]:
            prev = i, x, y
            continue
        assert prev[0] == i - 1
        a, c, t = [prev[1], x], [prev[2], y], [truth[i - 1], truth[i]]
        choices = scores(a, c, t) if preset is None else {(4, "predicted"): preset[i]}
        for tag, mask in choices.items():
            d0 = None
            for j in range(2):
                out = c[j].copy()
                out[mask] = a[j][mask]
                m = g.assess6.metrics(out, t[j], k)[0]
                delta = g.assess6.luma(out.astype("f")) - g.assess6.luma(t[j].astype("f"))
                data[tag].append(
                    dict(
                        frame=i - 1 + j,
                        area=mask.mean(),
                        psnr=m["psnr"],
                        ssim=m["ssim"],
                        tmae=g.avg(abs(delta - d0)) if j else None,
                        roi=g.avg(abs(delta[g.box])),
                    )
                )
                d0 = delta
    for (z, policy), seq in data.items():
        assert len(seq) == 20
        row = dict(scene=k, block=z, selection=policy, area=mean(r["area"] for r in seq))
        ok = True
        for group in ("main", "extra", "gate"):
            rows = [
                r
                for r in seq
                if (r["frame"] in (16, 103, 229) if group == "gate" else g.labels[r["frame"]] == group)
            ]
            for metric in ["roi"] if group == "gate" else ["psnr", "ssim", "tmae"]:
                value = mean(x[metric] for x in rows if x[metric] is not None)
                orig = float(native[group][metric])
                d = value / orig if metric == "tmae" else value - orig
                row[group + "_" + metric] = d
                ok &= bool(dict(psnr=d >= -0.30, ssim=d >= -0.003, tmae=d <= 1.10, roi=d <= 0)[metric])
        row["passes_numbers"] = int(ok)
        yield row


if __name__ == "__main__":
    for k in sys.argv[1:] or keys:
        out = list(run(k))
        with (here / (k + "-paired.csv")).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(out[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(out)
        for row in out:
            print(
                k,
                row["block"],
                row["selection"],
                row["passes_numbers"],
                round(row["gate_roi"], 5),
                flush=True,
            )
