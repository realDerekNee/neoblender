"""Per-metric best-case costs for choices between the decoded candidate and control."""

from ceilings import g, q, p, here, keys
import numpy as np
import csv
import itertools
import sys

dims = (40, 8, 1)
pixels = 1080 * 1920


def tiles(z, size):
    if size == 1:
        return z.ravel().astype("d")
    return z.reshape(1080 // size, size, 1920 // size, size).sum((1, 3), dtype="d").ravel()


def best(gains):
    z = np.maximum(0, gains)
    z.sort()
    return np.r_[0.0, np.cumsum(z[::-1], dtype="d")]


def relaxed(only_a, only_b, both):
    left = np.maximum(np.maximum(only_a, only_b), 0.5 * both)
    return best(np.concatenate((left, both - left)))[::2]


def small_check():
    # Compare the relaxation to exact feasible schedules with two independent caps.
    rng = np.random.default_rng(711)
    n = 4
    choices = np.array(list(itertools.product(range(4), repeat=n)))
    limit = np.maximum((choices & 1).sum(1), (choices >> 1).sum(1))
    for _ in range(128):
        profits = rng.integers(-24, 25, (4, n))
        profits[0] = 0
        sums = profits[choices, np.arange(n)].sum(1)
        relaxed_gain = relaxed(*profits[1:])
        fixed = best(profits[3])
        for t in range(n + 1):
            reached = sums[limit <= t].max()
            assert fixed[t] <= reached <= relaxed_gain[t]
            fixed_mask = np.all((choices == 0) | (choices == 3), axis=1) & (limit <= t)
            assert sums[fixed_mask].max() == fixed[t]


def analyze(k):
    truth = q.reference_reader(k, True)
    gate_pixels = np.zeros((1080, 1920), "f")
    gate_pixels[g.box] = 1
    records = q.table(p / (k + "-proposal-quality.csv"))
    base = {r["group"]: r for r in records if r["method"] == "base"}
    test = {r["group"]: r for r in records if r["method"] == "new"}
    totals = {}

    def add(block, quantity, group, curve):
        key = (block, quantity, group)
        if key not in totals:
            totals[key] = np.zeros_like(curve)
        totals[key] += curve

    stream = zip(g.frames(p / f"{k}-64.mp4"), g.frames(p / f"{k}-proposal.mp4"), strict=True)
    stock0, raw0, previous = None, None, -100
    for i, (a, c) in enumerate(stream):
        if i not in truth:
            continue
        y = g.assess6.luma(truth[i].astype("f"))
        stock, raw = [g.assess6.luma(x.astype("f")) - y for x in (a, c)]
        group = g.labels[i]
        stock_e, raw_e = [((x.astype("i4") - truth[i]) ** 2).sum(2) for x in (a, c)]
        for size in dims:
            gain = best(tiles(raw_e - stock_e, size))
            add(size, "psnr", group, 10 * np.log10(stock_e.sum() / (raw_e.sum() - gain)))
            if i in (16, 103, 229):
                entering = tiles((abs(raw) - abs(stock)) * gate_pixels, size)
                add(size, "roi", "gate", (entering.sum() - best(entering)) / (960 * 540))
            if i - 1 in g.pairs[group]:
                assert previous + 1 == i
                cost = tiles(abs(raw - raw0), size)
                both = cost - tiles(abs(stock - stock0), size)
                front = cost - tiles(abs(raw - stock0), size)
                back = cost - tiles(abs(stock - raw0), size)
                add(size, "shared", group, (cost.sum() - best(both)) / pixels)
                add(size, "relaxed", group, (cost.sum() - relaxed(front, back, both)) / pixels)
        stock0, raw0, previous = stock, raw, i
    assert len(totals) == 7 * len(dims)
    for (size, kind, group), accumulated in totals.items():
        measure = "tmae" if kind in ("shared", "relaxed") else kind
        control, candidate = [float(x[group][measure]) for x in (base, test)]
        n = {"main": 6, "extra": 4, "gate": 3}[group]
        if kind == "psnr":
            values = accumulated / (2 * n)
            valid = values >= -0.30
        elif kind == "roi":
            values = accumulated / n
            valid = values <= 0
        else:
            values = accumulated / (n * control)
            valid = values <= 1.10
        assert abs(values[0] - (candidate / control if measure == "tmae" else candidate - control)) < 2e-6
        count = pixels // (size * size)
        assert len(values) == count + 1
        need = int(np.flatnonzero(valid)[0])
        yield dict(
            scene=k,
            block=size,
            metric=kind,
            group=group,
            blocks=count,
            needed=need,
            percent=100 * need / count,
            zero=values[0],
            at_five=values[count // 20],
            possible_at_five=int(valid[count // 20]),
        )


if __name__ == "__main__":
    small_check()
    for key in sys.argv[1:] or keys:
        rows = list(analyze(key))
        with (here / (key + "-bounds.csv")).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        for size in dims:
            tightest = max(
                (x for x in rows if x["block"] == size and x["metric"] != "shared"),
                key=lambda x: x["percent"],
            )
            print(key, size, tightest["metric"], tightest["group"], tightest["percent"], flush=True)
