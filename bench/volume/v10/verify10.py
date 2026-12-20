"""Offline check of per-frame eligibility, arithmetic, R8 matrix, blind layout and input hashes."""

import csv, sys, math, json, hashlib
from pathlib import Path
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "v9"))
from verify9 import frames, passed


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def failures(r):
    n, i = r["scene"], int(r["frame"])
    deficits = [] if int(r["sse"]) <= int(r["cy_sse"]) else ["full"]
    keys = ["frozen", "worst"]
    if n == "perfume":
        keys += ["body", "grain"]
    if n == "stage" and i == 60:
        keys += ["strip", "bias", "soft", "left"]
    for k in keys:
        v = float(r[k])
        w = float(r["cy_" + k])
        assert math.isfinite(v) and math.isfinite(w)
        if abs(v) > abs(w):
            deficits.append(k)
    return deficits


def status(rows, cy):
    n = rows[0]["scene"]
    assert len(set((r["build"], r["tag"], r["max_spp"], r["minimum"]) for r in rows)) == 1
    lost = []
    for r in rows:
        i = int(r["frame"])
        assert r["scene"] == n and i in frames
        assert r["sha256"] == r["file_sha"] and r["ref"] == r["target_sha"]
        assert len(set([r["sha256"], r["ref"], r["cycles"]])) == 3
        assert r["cycles"] == cy[i]["sha256"] == cy[i]["file_sha"]
        assert r["ref"] == cy[i]["reference"] == cy[i]["target_sha"]
        assert float(r["cy_seconds"]) == float(cy[i]["seconds"]) > 0 and float(r["seconds"]) > 0
        assert math.isclose(
            float(r["seconds"]), math.fsum(float(r[k]) for k in ["setup", "trace", "oidn", "other"])
        )
        assert all(
            math.isclose(float(r[p + "full"]) ** 2 * 1920 * 1080 * 3, int(r[p + "sse"]), rel_tol=1e-12)
            for p in ("", "cy_")
        )
        assert abs(float(r["worst"])) >= abs(float(r["frozen"])) and int(r["tiles_pass"]) <= int(r["tiles"])
        bad = failures(r)
        assert r["deficits"].split() == bad
        if bad:
            lost.append(i)
    assert len(rows) == len(set(int(r["frame"]) for r in rows))
    old = passed((n, rows[0]["tag"]), {int(r["frame"]): r for r in rows})
    eligible = not lost and old
    t = math.fsum(float(r["seconds"]) for r in rows)
    control = math.fsum(float(r["cy_seconds"]) for r in rows)
    return dict(
        scene=n,
        tag=rows[0]["tag"],
        minimum=rows[0]["minimum"],
        max_spp=rows[0]["max_spp"],
        tested=len(rows),
        full_count=sum(int(r["sse"]) <= int(r["cy_sse"]) for r in rows),
        frozen_count=sum(float(r["frozen"]) <= float(r["cy_frozen"]) for r in rows),
        worst_count=sum(float(r["worst"]) <= float(r["cy_worst"]) for r in rows),
        lost=" ".join(map(str, sorted(lost))),
        split_and_peaks=old,
        eligible=eligible,
        seconds=t,
        cy_seconds=control,
        ratio=control / t if eligible else "",
    )


def verify_port(folder, trials):
    plan = {"stage": {1, 6, 36, 60}, "phone": {6, 11, 16, 60}, "perfume": {6, 31, 36, 56}}
    key = lambda row: (row["scene"], int(row["frame"]))
    previous = {key(r): r for r in read(folder / "previous.csv")}
    probe = {key(r): r for r in trials if r["tag"] == "r8port"}
    pairs = read(folder / "port.csv")
    expected = {(scene, i) for scene, positions in plan.items() for i in positions}
    assert len(previous) == 39
    assert len(pairs) == len(probe) == 12 and {key(r) for r in pairs} == set(probe) == expected
    for r in pairs:
        prior = previous[key(r)]
        newer = probe[key(r)]
        assert r["r7"] == prior["sha256"] and r["r8"] == newer["sha256"]
        assert r["split_pass"] == newer["numeric"] == "True"
        assert float(r["r7_to_ref"]) == float(prior["full"])
        assert math.isclose(float(r["r8_to_ref"]), float(newer["full"]), rel_tol=1.0e-12)
        assert 0 <= float(r["rmse"]) <= float(r["max_delta"]) <= 1.0
        assert (r["same"] == "True") == (float(r["rmse"]) == 0.0)
        assert abs(float(r["r8_to_ref"]) - float(r["r7_to_ref"])) <= float(r["rmse"]) + 1.0e-12
    print("R7/R8:", len(pairs), "pairs, identical", sum(r["same"] == "True" for r in pairs))


def check_bottle(folder):
    """Recompute each paired change before pooling variance across independent engines."""
    from statistics import fmean, variance

    shots = {int(r["frame"]): r for r in read(folder / "matched.csv") if r["scene"] == "perfume"}
    body = read(folder / "body-components.csv")
    assert len(body) == len(shots) == 13 and {int(r["frame"]) for r in body} == set(shots)
    for row in body:
        for side in ("", "cy_"):
            total = float(shots[int(row["frame"])][side + "body"])
            dc2 = fmean(float(row[side + c]) ** 2 for c in "RGB")
            assert math.isclose(dc2, float(row[side + "dc"]) ** 2)
            assert math.isclose(total, float(row[side + "rmse"]))
            assert math.isclose(total**2, dc2 + float(row[side + "spatial"]) ** 2)
    measurements = defaultdict(dict)
    seeds = {n: {1237 + j * 3343 for j in range(12)} for n in [80, 512]}
    seeds[2048] = {4741 + j * 739 for j in range(6)}
    parts = ("volume+diffuse", "glossy", "transmission", "all")
    for r in read(folder / "bottle-seeds.csv"):
        n, seed = int(r["spp"]), int(r["seed"])
        assert r["engine"] == ("cycles" if n == 2048 else "line")
        assert seed in seeds[n] and r["part"] in parts and r["channel"] in set("RGB")
        values = measurements[n, r["part"], r["channel"]]
        assert seed not in values and r["sha_capped"] != r["sha_free"]
        assert math.isclose(float(r["uncapped"]) - float(r["capped"]), float(r["change"]), abs_tol=1e-15)
        values[seed] = r
    summary = read(folder / "bottle-clamp.csv")
    assert len(summary) == 24
    assert {(int(r["spp"]), r["part"], r["channel"]) for r in summary} == {
        (n, p, c) for n in [80, 512] for p in parts for c in "RGB"
    }
    for row in summary:
        for key in ("capped", "uncapped", "change"):
            errors = []
            for n, side in [(int(row["spp"]), "neo"), (2048, "cy")]:
                group = measurements[n, row["part"], row["channel"]]
                assert set(group) == seeds[n]
                data = [float(r[key]) for r in group.values()]
                assert math.isclose(fmean(data), float(row[key + "_" + side]), abs_tol=1e-15)
                errors.append(variance(data) / len(data))
            gap = float(row[key + "_neo"]) - float(row[key + "_cy"])
            assert math.isclose(gap, float(row[key + "_gap"]), abs_tol=1e-15)
            assert math.isclose(math.sqrt(sum(errors)), float(row[key + "_se"]), abs_tol=1e-15)
    print("Bottle: 13 MSE decompositions and 24 paired estimates verified")


def check(folder, images=False):
    c = read(folder / "cycles.csv")
    assert len(c) == 39
    shots = ("phone", "perfume", "stage")
    cy = {}
    for n in shots:
        g = {int(v["frame"]): v for v in c if v["scene"] == n}
        assert passed((n, "cycles"), g)
        cy[n] = g
    data = read(folder / "trials.csv")
    verify_port(folder, data)
    groups = defaultdict(list)
    for row in data:
        groups[row["scene"], row["tag"]].append(row)
    recorded = read(folder / "tiers.csv")
    assert len(recorded) == len(groups)
    for r in recorded:
        result = status(groups[r["scene"], r["tag"]], cy[r["scene"]])
        for k, v in result.items():
            assert str(v) == r[k] or isinstance(v, float) and math.isclose(v, float(r[k])), (k, v, r[k])
    best = read(folder / "matched.csv")
    assert len(best) == 39
    for n in shots:
        rows = [r for r in best if r["scene"] == n]
        assert len(rows) == 13
        for r in rows:
            assert r in groups[n, r["tag"]]
            if images:
                assert sha(r["path"]) == r["sha256"]
        summary = status(rows, cy[n])
        ok = [r for r in recorded if r["scene"] == n and r["eligible"] == "True"]
        if ok:
            assert summary["tag"] == min(ok, key=lambda r: float(r["seconds"]))["tag"]
        print(summary)
    for name, size in [("checks", 45), ("needle", 6)]:
        raw = read(folder / "r8" / (name + ".csv"))
        assert len(raw) == size * 2
        for label in ("product", "physics"):
            ok = [r for r in raw if r["run"] == label and r["passed"] == "True"]
            assert len(ok) == size == len(set(r["check"] for r in ok))
    raw = read(folder / "clamp/paired.csv")
    assert len(raw) == 32
    for mode in ["cross", "unclamped"]:
        samples = [r for r in raw if r["condition"] == mode]
        assert len(set(r["seed"] for r in samples)) == 16
        assert all(
            r["continuation_hash"] == r["audit_hash"]
            and float(r["volume_minus_R7"]) == float(r["audit_minus_R7"]) == 0
            for r in samples
        )
        print(
            mode,
            100
            * (
                math.fsum(float(r["volume"]) for r in samples) / math.fsum(float(r["audit"]) for r in samples)
                - 1
            ),
        )
    blind = json.loads((folder / "blind.json").read_text())
    assert sha(folder.parent / "blind-200.png") == blind["plate"]
    assert len(blind["layout"]) == 3
    for n, r in zip(shots, blind["layout"]):
        weak = min(
            (x for x in best if x["scene"] == n), key=lambda x: (float(x["margin_detail"]), int(x["frame"]))
        )
        assert r["scene"] == n and r["frame"] == int(weak["frame"]) and r["first"] in (0, 1)
        assert r["hashes"] == [weak["sha256"], weak["cycles"]]
    print("OK")


if __name__ == "__main__":
    assert __debug__
    check_bottle(Path(sys.argv[1]))
    check(Path(sys.argv[1]), "--images" in sys.argv)
