"""Decompose the cross-branch difference into raw MC error and nonlinear loss."""

from metric10 import *
import json

folder = base / "clamp"
names = ("audit", "volume", "continuation")


def main():
    out = folder
    seeds = sorted(int(r["seed"]) for r in read(proof / "r7/cross.csv"))
    assert len(set(seeds)) == len(seeds) == 16
    traces = {}
    for n in names:
        data = [
            json.loads(line[6:])
            for line in (out / n / "raw.log").read_text().splitlines()
            if line.startswith("TALLY ")
        ]
        assert len(data) == 32
        traces[n] = {r["name"]: np.asarray(r["depth"], dtype=float) for r in data}
    labels = [
        "events",
        "clipped",
        "raw_r",
        "raw_g",
        "raw_b",
        "after_r",
        "after_g",
        "after_b",
        "gt300",
        "gt3000",
        "max_sum",
    ]
    denominator = 24 * 16 * 2048
    tallies = []
    measures = []
    for s in seeds:
        for name in names:
            for depth, (a, b) in enumerate(zip(traces[name][str(s)], traces[name]["free" + str(s)])):
                assert b[1] == 0 and a[0] == b[0] and a[1] <= a[0] and (depth or a[1] == 0)
                assert np.allclose(a[2:5], b[5:8], rtol=1e-9)
                tallies.append(
                    dict(
                        engine=name,
                        seed=s,
                        depth=depth,
                        **dict(zip(labels, a)),
                        raw=a[2:5].mean() / denominator,
                        used=a[5:8].mean() / denominator,
                        loss=(a[2:5] - a[5:8]).mean() / denominator
                    )
                )
        for mode, pre in [("cross", ""), ("unclamped", "free")]:
            item = dict(seed=s, condition=mode)
            old = next(r for r in read(proof / ("r7/" + mode + ".csv")) if int(r["seed"]) == s)
            for name in names:
                p = out / name / (pre + str(s) + ".f32")
                v = np.fromfile(p, "<f4").reshape(-1, 3)
                assert v.shape == (384, 3)
                item[name] = v.mean(dtype=float)
                item[name + "_hash"] = sha(p)
                if name in old:
                    item[name + "_minus_R7"] = item[name] - float(old[name])
            measures.append(item)
    dump(out / "tallies.csv", tallies)
    dump(out / "paired.csv", measures)
    report = {}
    rng = np.random.default_rng(551734)
    ids = rng.integers(0, len(seeds), size=(50000, len(seeds)))
    for mode in ["cross", "unclamped"]:
        subset = [r for r in measures if r["condition"] == mode]
        values = np.asarray([[r[k] for k in names] for r in subset])
        dist = 100 * (values[:, 1][ids].sum(1) / values[:, 0][ids].sum(1) - 1)
        rec = {
            "means": values.mean(0).tolist(),
            "delta_pct": 100 * (values[:, 1].sum() / values[:, 0].sum() - 1),
            "paired_95": np.percentile(dist, [2.5, 97.5]).tolist(),
            "control_matches": sum(r["audit_hash"] == r["continuation_hash"] for r in subset),
            "control_max": abs(values[:, 2] - values[:, 0]).max(),
            "max_drift_from_R7": max(abs(r[name + "_minus_R7"]) for r in subset for name in names[:2]),
        }
        print(mode, rec)
        report[mode] = rec
    for name in names:
        for depth in [0, 1, 2, 3, "total"]:
            rows = [r for r in tallies if r["engine"] == name and (r["depth"] == depth or depth == "total")]
            scores = [sum(r[k] for r in rows) / 16 for k in ("raw", "used", "loss")]
            events = [int(sum(r[k] for r in rows)) for k in ("events", "clipped", "gt300", "gt3000")]
            print(name, depth, np.round(scores, 6), events)
    (folder / "aggregate.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
