"""Disjoint terminal accounting; do not count passthrough or a cavity as extra energy."""

from run12 import *
from collections import defaultdict
from intervals import load, save, PARTS, welch
import numpy as np


def collapse():
    out = folder / "proof"
    raw = []
    by_lamp = []
    means = []
    for reg, files in [
        ("tiny", list((root / "amounts").glob("n-*.events.csv"))),
        ("body", [next((root / f"wide{i}").glob("n-*.events.csv")) for i in range(3)]),
    ]:
        endpoints = defaultdict(lambda: np.zeros((len(files), 6)))
        lights = defaultdict(lambda: np.zeros((len(files), 6)))
        for i, f in enumerate(sorted(files)):
            for z in load(f):
                br = PARTS[int(z["branch"])]
                ev = z["event"]
                age = "post-scatter" if int(z["volumes"]) else "before-scatter"
                if ev == "in_scatter":
                    ev = "phase"
                if ev == "lamp" and int(z["bounce"]) == 1 and age == "before-scatter":
                    ev = "first-lamp"
                alpha = int(z["alpha"]) > 0
                val = float(z["R"])
                v = np.array(
                    [
                        val,
                        float(z["uncapped_R"]) - val,
                        alpha * val,
                        int(z["gap_start"]) * val,
                        int(z["wet_scatter"]) * val,
                        int(z["n"]),
                    ]
                )
                for part in (br, "all"):
                    endpoints[part, ev, age][i] += v
                    if ev in ("surface", "lamp", "phase"):
                        lights[part, ev, z["light"]][i] += v
        fields = ["R", "clamp_loss", "alpha_R", "from_gap_R", "after_liquid_R", "terms"]
        for (b, event, age), v in sorted(endpoints.items()):
            k = dict(region=reg, branch=b, event=event, when=age)
            means.append(dict(**k, **dict(zip(fields, v.mean(0))), **welch(v[:, 0])))
            for f, arr in zip(sorted(files), v):
                raw.append(dict(**k, seed=int(f.name.split(".")[0].split("-")[1]), **dict(zip(fields, arr))))
        for (b, event, lamp), v in sorted(lights.items()):
            by_lamp.append(
                dict(
                    region=reg,
                    branch=b,
                    event=event,
                    light=lamp,
                    **dict(zip(fields, v.mean(0))),
                    **welch(v[:, 0]),
                )
            )
        regrows = [z for z in means if z["region"] == reg]
        expected = load(out / ("fresh-ci.csv" if reg == "tiny" else "wide-ci.csv"))
        for branch in PARTS:
            total = sum(z["R"] for z in regrows if z["branch"] == branch)
            assert abs(total - float(next(z["A"] for z in expected if z["component"] == branch))) < 3e-6
    for k, v in [("endpoint-seeds", raw), ("endpoint-ci", means), ("end-lamps", by_lamp)]:
        save(out / (k + ".csv"), v)


if __name__ == "__main__":
    collapse()
