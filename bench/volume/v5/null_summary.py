"""Independent linear Cycles ratios with and without path termination."""

import json, sys
from pathlib import Path
from references import base
from evidence import table


def compute():
    result = []
    for group in ("low", "high"):
        path = base / "explicit" / (group + ".json")
        if not path.exists():
            continue
        data = json.loads(path.read_text())
        baseline = data[1]["mean"]
        for a, b in zip(data[::2], data[1::2]):
            assert a["route"] == b["route"] and b["policy"] == "no_rr"
            row = dict(
                group=group,
                route=a["route"],
                normal=a["mean"],
                no_rr=b["mean"],
                ratio=a["mean"] / b["mean"],
                sd=a["sd_pixel"],
                no_rr_vs_vacuum=b["mean"] / baseline,
            )
            count, terminal = {
                "vacuum": (0, 0),
                "inside": (0, 1),
                "whole": (0, 1),
                "last": (0, 1),
                "enter": (1, 1),
                "cross": (2, 0),
                "previous_enter": (1, 1),
                "origin_enter": (1, 1),
                "reenter": (3, 1),
                "previous_reenter": (3, 1),
            }[a["route"]]
            probability = 1.0
            tp = 0.25
            for _ in range(count):
                rr = tp**0.5
                probability *= rr
                tp /= rr
            ratio = (probability if group == "high" else 1.0) * (tp**0.5 if terminal else 1.0)
            row.update(
                boundaries=count,
                ends_in_fog=terminal,
                prediction_zero_density_limit=ratio,
                delta=row["ratio"] - ratio,
            )
            print(
                group,
                a["route"],
                *[round(row[k], 5) for k in ("normal", "no_rr", "ratio", "no_rr_vs_vacuum")]
            )
            result.append(row)
    dark = base / "explicit/dark.json"
    if dark.exists():
        assert all(float(k["mean"]) == 0 for k in json.loads(dark.read_text()))
    if result and len(sys.argv) > 1:
        table(Path(sys.argv[1]) / "cycles-null.csv", result)


if __name__ == "__main__":
    compute()
