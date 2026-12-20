"""Paired resampling by seed. Do not treat dependent pixels as independent observations."""

from run9 import base
from evidence import table
import numpy as np, csv


def paired(source="new64", dest=base / "paired.csv"):
    gen = np.random.default_rng(21403)
    rows = []
    values = []
    rounds = (
        [("cadence", "pilot", "m64"), ("fresh", "control", "new64")]
        if source == "new64"
        else [(source, "control", source)]
    )
    for path, src, dst in rounds:
        with (base / (path + ".csv")).open() as f:
            data = [r for r in csv.DictReader(f) if r["scene"] == "crescent"]
        pair = [next(r for r in data if r["variant"] == tag and r["stage"] == "png") for tag in (src, dst)]
        v = np.stack([np.fromstring(r["samples"], sep=" ") for r in pair])
        assert v.shape[1] == int(pair[0]["seeds"])
        values.append(v)
    groups = (
        zip(["development", "fresh", "pooled"], [*values, np.concatenate(values, axis=1)])
        if len(values) == 2
        else [("fresh", values[0])]
    )
    for method, z in groups:
        sd = np.std(z, axis=1, ddof=1)
        draws = gen.integers(z.shape[1], size=(20000, z.shape[1]))
        old, new = z[:, draws].std(axis=2, ddof=1)
        lo, hi = np.quantile(100 * (1 - new / old), [0.025, 0.975])
        row = dict(
            dataset=method,
            count=z.shape[1],
            red_sd_before=sd[0],
            red_sd_after=sd[1],
            improvement_pct=100 * (1 - sd[1] / sd[0]),
            low95=lo,
            high95=hi,
            red_mean_before=z[0].mean(),
            red_mean_after=z[1].mean(),
        )
        rows.append(row)
        print(method, *[round(x, 4) for x in list(row.values())[1:]])
    table(dest, rows)


if __name__ == "__main__":
    paired()
