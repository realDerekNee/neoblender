"""Post-hoc work accounting. Never read by the two delivery programs or graders."""

from collections import Counter
from statistics import mean
import sys

from score14 import area, counts13, delivery, g, keys, p, read, q

pixels = area * 240


def work(k, verify):
    a, consistent = delivery(k, k)
    assert a["overlap"] and a["exe"] == read("frozen")["exe"]
    hist = Counter()
    paths = history = aux = discarded = 0
    for job in a["jobs"]:
        if not job["finished"]:
            discarded += sum(c["done"] for c in job["counters"])
            continue
        s = job["result"]
        assert job["finished"] == s["motion"] == s["keys"] == 20 and s["filter"] == "metal-nn"
        assert s["interiors"] == 0 and s["repairs"] == 0
        result = counts13.check(job["counters"], s)
        assert result == job["verified"] and result["matched"] and job["paths"] == result["total"]
        paths += result["total"]
        history += s["history"]
        aux += s["guide"]
        for entry in job["counters"]:
            if entry["kind"] == "observed":
                hist.update({int(n): v for n, v in entry["hist"].items()})
    assert sum(hist.values()) == pixels and set(hist) <= {2, 4, 12, 40, 64}
    assert sum(s * n for s, n in hist.items()) == paths - aux and aux == 240 * 320 * 180 * 4
    assert 0 <= history <= pixels
    rows = []
    for n in (2, 4, 12, 40, 64):
        rows.append(
            dict(
                layer=str(n),
                pixels=hist[n],
                pixel_fraction=hist[n] / pixels,
                paths=hist[n] * n,
                path_fraction=hist[n] * n / paths,
            )
        )
    rows.append(
        dict(layer="guide", pixels=aux // 4, pixel_fraction="", paths=aux, path_fraction=aux / paths)
    )
    g.store(k + "-allocation.csv", rows, verify)
    main = dict(
        scene=k,
        continuous=consistent,
        wall=a["wall"],
        actual_spp=paths / pixels,
        path_ratio=64 * pixels / paths,
        total=paths,
        with_history=history / pixels,
        light_area=(hist[2] + hist[4]) / pixels,
        light_cost=(hist[2] * 2 + hist[4] * 4) / paths,
        heavy_area=(hist[40] + hist[64]) / pixels,
        heavy_cost=(hist[40] * 40 + hist[64] * 64) / paths,
        attempts=len(a["jobs"]),
        confirmed_waste=discarded,
    )
    print(
        k,
        "effective spp %.5f, %.2f s, 2–4 %.2f%%, 40–64 %.2f%% using %.2f%% of paths, history %.2f%%"
        % (
            main["actual_spp"],
            a["wall"],
            main["light_area"] * 100,
            main["heavy_area"] * 100,
            main["heavy_cost"] * 100,
            main["with_history"] * 100,
        ),
        flush=True,
    )
    return main


def area_differences(k, verify):
    table = g.table(p / (k + "-contrast.csv"))
    assert len(table) == 60
    denom = area * 20
    assert sum(int(x["pixels"]) for x in table) == denom
    result = []
    for key in ("low", "medium", "high"):
        subset = [x for x in table if x["contrast"] == key]
        assert [int(x["frame"]) for x in subset] == g.ids
        n, base, new = [sum(int(x[k]) for x in subset) for k in ("pixels", "base_sse", "new_sse")]
        result.append(
            dict(
                scene=k,
                contrast=key,
                fraction=n / denom,
                base_mse=base / (3 * n),
                new_mse=new / (3 * n),
                delta_full_mse=(new - base) / (3 * denom),
            )
        )
    g.store(k + "-contribution.csv", result, verify)
    print(k, "RGB MSE contributions", [round(x["delta_full_mse"], 6) for x in result])


def cost(k, w, verify):
    (score,) = q.table(p / (k + "-result.csv"))
    assert int(score["valid_paths"]) == w["total"] and abs(float(score["wall"]) - w["wall"]) < 1.0e-6
    a, c = read(k + "-64"), read(k)
    old = sum(j["seconds"] for j in a["jobs"])
    new = sum(j["seconds"] for j in c["jobs"])
    # Timers reported by each implementation may differ in scope. Use child wall
    # for the independent rendering-only comparison. Never sum overlapping stages.
    target = a["wall"] / 10
    rows = q.table(p / (k + "-stages.csv"))
    for step in ("input", "decoded"):
        base, trial = [
            mean(
                float(r["mae"])
                for r in rows
                if r["arm"] == arm
                and r["version"] == step
                and r["region"] == "center"
                and int(r["frame"]) in (16, 103, 229)
            )
            for arm in ("base", "new")
        ]
        w[step + "_roi_delta"] = trial - base
    quality = q.table(p / (k + "-quality.csv"))
    base, trial = [float(x["roi"]) for x in quality if x["group"] == "gate"]
    assert abs(trial - base - w["decoded_roi_delta"]) < 1.0e-6
    w.update(
        base=a["wall"],
        target=target,
        seconds_to_cut=c["wall"] - target,
        fraction_to_cut=1 - target / c["wall"],
        speed=a["wall"] / c["wall"],
        render_only=old / new,
        base_child=old,
        new_child=new,
        base_outside_child=a["wall"] - old,
        new_outside_child=c["wall"] - new,
        new_encode_sum=sum(x["encoder_cpu_wall"] for x in c["groups"]),
        base_continuity=not a["checks"]["veto"],
        passed=score["accepted"],
        met=score["ten_x"],
    )
    print(
        k,
        "delivery %.3fx, render-only %.3fx, relative to 10x %+.2f seconds, ROI delta %+.6f -> %+.6f"
        % (w["speed"], w["render_only"], w["seconds_to_cut"], w["input_roi_delta"], w["decoded_roi_delta"]),
    )
    area_differences(k, verify)
    return w


if __name__ == "__main__":
    selected = [k for k in keys if k in sys.argv] or keys
    verify = "--verify" in sys.argv
    rows = []
    for k in selected:
        item = work(k, verify)
        if "--work" not in sys.argv:
            rows.append(cost(k, item, verify))
    if len(rows) == 3:
        g.store("budget.csv", rows, verify)
