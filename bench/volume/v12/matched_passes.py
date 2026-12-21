"""Keep passes identical for both Cycles renders in a clamp comparison.
The previously saved limits-* table uses a beauty without light groups as
its baseline. The paired mixed-pass and identical-pass estimates must remain
separately recoverable. Only the tiny Neo window has a full unclamped rerun.
"""

from pathlib import Path
import sys
from intervals import PARTS, load, save, contrast
import numpy as np


def estimate(top):
    proof = top / "proof"
    limits = load(proof / "limits-seeds.csv")
    sources = load(proof / "groups-seeds.csv")
    output = []
    summaries = []
    lamps = ["Key", "Spot", "Area"]
    fields = PARTS + lamps
    for region, n in [("tiny", 32), ("body", 6)]:
        collector = {}
        for engine in ["cycles", "neo"]:
            for state in ["on", "off"]:
                if engine == "cycles":
                    name = {
                        "tiny_on": "groups",
                        "tiny_off": "unlimited",
                        "body_on": "widegroups",
                        "body_off": "bodyfree",
                    }[region + "_" + state]
                    files = sorted((top / "references").glob(name + "-*.npz"))
                    assert len(files) == n
                    points = {}
                    for path in files:
                        with np.load(path) as data:
                            d = data["data"]
                            if region == "tiny":
                                d = d[10:22, 10:22]
                            v = {
                                k.split(".")[1]: d[..., i].astype("f8")
                                for i, k in enumerate(data["names"])
                                if k.endswith(".R")
                            }

                        def part(key):
                            return np.mean(
                                (v[key + " Direct"] + v[key + " Indirect"])
                                * v.get(key + " Color", 1.0)
                            )

                        row = [
                            part("Diffuse") + part("Volume"),
                            part("Glossy"),
                            part("Transmission"),
                            v["Combined"].mean(),
                        ]
                        row.extend(
                            next(t for k, t in v.items() if k.endswith(a)).mean()
                            for a in lamps
                        )
                        points[int(path.stem.split("-")[1])] = np.array(row)
                else:
                    branch = "R" if state == "on" else "without_limits"
                    led = (
                        "stock" if (state == "on" or region == "body") else "actual-off"
                    )
                    label = "replay" if region == "body" and state == "off" else "on"
                    table = {
                        int(z["seed"]): [float(z[k]) for k in lamps]
                        for z in sources
                        if (z["region"], z["mode"], z["clamp"]) == (region, led, label)
                    }
                    points = {
                        int(z["seed"]): np.array(
                            [float(z[k]) for k in PARTS] + table[int(z["seed"])]
                        )
                        for z in limits
                        if (z["size"], z["engine"], z["key"]) == (region, "neo", branch)
                    }
                    assert len(points) == (32 if region == "tiny" else 3)
                collector[engine, state] = points
                for i, vec in sorted(points.items()):
                    assert (
                        abs(sum(vec[:3]) - vec[3]) < 1.0e-5
                        and abs(sum(vec[4:]) - vec[3]) < 1.0e-5
                    )
                    output.append(
                        dict(
                            region=region,
                            engine=engine,
                            state=state,
                            seed=i,
                            **dict(zip(fields, vec)),
                        )
                    )
        for state in ("on", "off", "lost"):

            def make(engine):
                a, b = collector[engine, "on"], collector[engine, "off"]
                assert a.keys() == b.keys()
                return np.stack(
                    [
                        {"on": a[i], "off": b[i], "lost": b[i] - a[i]}[state]
                        for i in sorted(a)
                    ]
                )

            summaries.extend(
                contrast(make("neo"), make("cycles"), region + "_" + state, fields)
            )
    return output, summaries


if __name__ == "__main__":
    top = Path(sys.argv[1])
    data, summary = estimate(top)
    if "--verify" in sys.argv:
        for part, tab in [("seeds", data), ("ci", summary)]:
            truth = load(top / f"proof/matched-clamp-{part}.csv")
            assert len(truth) == len(tab)
            for a, b in zip(truth, tab):
                for key, v in b.items():
                    if isinstance(v, str):
                        assert v == a[key]
                    else:
                        assert np.isclose(float(a[key]), v, rtol=1.0e-9, atol=1.0e-11)
        print("same-light-passes OK")
    else:
        save(top / "proof/matched-clamp-seeds.csv", data)
        save(top / "proof/matched-clamp-ci.csv", summary)
