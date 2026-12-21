"""Cross-check the report from archived CSVs and receipts. No rendering or media I/O."""

import argparse
import csv
from math import isclose
from statistics import mean

from closeout import docs, read, shots, write


def table(name):
    with (docs / (name + ".csv")).open(newline="") as stream:
        return list(csv.DictReader(stream))


def inspected(k, exposure):
    base, new = exposure[k + "-64"], exposure[k]
    assert all(r["complete"] == "True" and int(r["frames"]) == 240 for r in (base, new))
    assert float(base["spp"]) == 64
    control, result = read(docs / (k + "-64.json")), read(docs / (k + ".json"))
    assert control["exe"] == read(docs / "base-build.json")["exe"]
    assert result["exe"] == read(docs / "frozen.json")["exe"]
    (check,) = table(k + "-verdict")
    a, b = float(base["wall_s"]), float(new["wall_s"])
    assert a == control["wall"] == float(check["base"])
    assert b == result["wall"] == float(check["wall"])
    assert isclose(a / b, float(check["speed"])) and isclose(float(check["avg_spp"]), float(new["spp"]))
    assert len(table(k + "-movement")) == 239
    movie = table(k + "-slow-check")
    assert len(movie) == 960 and [(int(x["source"]), int(x["output"])) for x in movie] == [
        (i // 4, i) for i in range(960)
    ]
    data = table(k + "-frames")
    seen = {int(x["frame"]) for x in data}
    starts = (16, 30, 59, 76, 103, 134, 146, 187, 201, 229)
    assert seen == {i + j for i in starts for j in (0, 1)}
    for method, key in (("base", k + "-64"), ("new", k)):
        source = table(key + "-observed")
        target = [x for x in data if x["method"] == method]
        assert len(source) == len(target) == 20
        for r, s in zip(source, target, strict=True):
            assert r["frame"] == s["frame"] and r["group"] == s["group"]
            for metric in ("psnr", "ssim", "roi", "tmae"):
                assert r[metric] == s[metric] or abs(float(r[metric]) - float(s[metric])) < 1e-6

    def metric(key, cohort):
        rows = [x for x in data if x[key] and (
            int(x["frame"]) in (16, 103, 229) if cohort == "gate" else x["group"] == cohort
        )]
        m, n = [mean(float(x[key]) for x in rows if x["method"] == arm) for arm in ("base", "new")]
        return n / m if key == "tmae" else n - m

    change = {"center": metric("roi", "gate")}
    passed = change["center"] <= 0 and check["continuous"] == "True"
    for group in ("main", "extra"):
        delta = {s: metric(s, group) for s in ("psnr", "ssim", "tmae")}
        change.update({group + "_" + key: val for key, val in delta.items()})
        passed &= delta["psnr"] >= -0.30 and delta["ssim"] >= -0.003 and delta["tmae"] <= 1.10
    assert all(abs(float(check[key]) - val) < 1e-9 for key, val in change.items())
    assert passed == (check["global_gate"] == "True")
    samples = table(k + "-detail")
    edges = {(x["region"], x["arm"]): float(x["edge_mae"]) for x in samples
             if x["stage"] == "decoded" and x["edge_mae"]}
    regions = {"attic": ("metal", "eye"), "cloister": ("plinth",), "cone": ()}[k]
    assert len(edges) == 2 * len(regions)
    local = all(edges[r, "new"] <= edges[r, "base"] for r in regions)
    assert local == (check["edge_gate"] == "True")
    passed &= local
    assert passed == (check["passed"] == "True")
    assert (passed and min(change["main_psnr"], change["extra_psnr"]) >= 0) == (check["strict_all"] == "True")

    contrast = table(k + "-contrast")
    by_level = []
    for level in ("low", "medium", "high"):
        rows = [x for x in contrast if x["contrast"] == level]
        assert len(rows) == 20 and {int(x["frame"]) for x in rows} == seen
        pixels, s, t = [sum(int(r[key]) for r in rows) for key in ("pixels", "base_sse", "new_sse")]
        by_level.append(dict(scene=k, contrast=level, pixels=pixels, base_sse=s, new_sse=t, relative=t / s - 1))
    assert sum(x["pixels"] for x in by_level) == 20 * 1920 * 1080
    print(k, f"{a:.3f} / {b:.3f} = {a / b:.5f}", "passed", passed)
    return dict(scene=k, control_s=a, candidate_s=b, speed=a / b, actual_spp=float(new["spp"]),
                control_retries=base["retries"], candidate_retries=new["retries"],
                **change, local_pass=local, quality_pass=passed,
                five_x=passed and a / b >= 5, ten_x=passed and a / b >= 10), by_level


def main(action):
    coverage = {r["stream"]: r for r in table("coverage")}
    assert read(docs / "base-build.json")["head"] == read(docs / "candidate-build.json")["head"]
    overview, levels = [], []
    for k in shots:
        if not (docs / f"{k}-verdict.csv").exists():
            print(k, "no complete verdict")
            continue
        row, groups = inspected(k, coverage)
        overview.append(row)
        levels.extend(groups)
    write("overview.csv", overview, action)
    write("contrast.csv", levels, action)
    print("complete verdicts", len(overview), "of", len(shots))


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("action", choices=["collect", "verify"])
    main(args.parse_args().action)
