"""Post-hoc classroom error budget. Only reduces error arrays; never synthesizes frames."""

import csv
import numpy as np
from measure import film, movie, out, reference, frameset, csvout


def profile():
    shots = {"classroom-fast", "base"}
    ids = sorted(i + d for i in frameset("classroom") for d in [0, 1])
    paths = {k: film(movie("classroom", k), ids) for k in shots}
    sizes = [8, 24, 40, 120]
    budgets = {s: [] for s in sizes}
    totals = []
    stock = []
    for i in ids:
        ref = reference("classroom", i)
        err = {k: np.mean((next(stream).astype("f") - ref) ** 2, axis=2) for k, stream in paths.items()}
        fast = err["classroom-fast"]
        totals.append(fast.mean(dtype="d"))
        stock.append(err["base"].mean(dtype="d"))
        delta = fast - err["base"]
        for s in sizes:
            rows = delta.reshape(1080 // s, s, 1920 // s, s).sum((1, 3), dtype="d").ravel()
            # Idealized, noiseless choice of the best k patches, with the
            # exact measured error of the baseline in each. No feather cost.
            budgets[s].append(np.cumsum(np.maximum(np.sort(rows)[::-1], 0)) / delta.size)
    for stream in paths.values():
        assert next(stream, None) is None

    def db(mse):
        return np.mean(10 * np.log10(255**2 / mse), axis=0)

    limit = max(db(np.array(stock)) - 0.30, 38.51)
    with (out / "deliveries.csv").open() as f:
        job = next(r for r in csv.DictReader(f) if r["method"] == "classroom-fast")
    allowance = float(job["original_total"]) / 10 - float(job["wall"])
    # A scale comparison only. This ignores occlusion, hardware cost,
    # fixed latency and any potential savings from a different estimator.
    ratio = max(0.0, allowance) / float(job["original_ok"])
    results = []
    for s in sizes:
        left = np.asarray(totals)[:, None] - np.array(budgets[s])
        quality = db(left)
        count = int(np.nonzero(quality >= limit)[0][0]) + 1
        n = quality.size
        results.append(
            dict(
                tile=s,
                count=count,
                per_frame=n,
                area=count / n,
                original=db(np.array(stock)),
                fast=db(np.array(totals)),
                target=limit,
                spare_seconds=allowance,
                cost_scale=ratio,
                db_at_scale=quality[int(n * ratio) - 1] if int(n * ratio) else db(np.array(totals)),
                db_at_5pct=quality[int(0.05 * n) - 1],
                db_at_10pct=quality[int(0.10 * n) - 1],
                db_at_count=quality[count - 1],
            )
        )
    csvout(out / "classroom-coverage.csv", results)


if __name__ == "__main__":
    profile()
