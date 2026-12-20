"""Offline gate. Use complete R8 deliveries, measured GPU work and the frozen R15 crops."""

import sys
from hashlib import sha256
from statistics import mean

from offline15 import (
    keys,
    docs,
    g,
    references,
    read,
    q,
    delivery,
    observed14,
    boxes,
    detail,
    unpack,
    check_sealed,
)
import stages14
import retries14


def controls(k, verify):
    check_sealed(k, verify)
    observed14.measure(k, verify)
    g.score(k, verify)
    events = retries14.audit(k)
    if events:
        g.store(k + "-retries.csv", events, verify)
    film, _ = delivery(k, k)
    want = read("candidate-build")
    freeze = read("frozen")
    assert want["exe"] == freeze["exe"] == film["exe"]
    assert all(q.sha(docs / f) == h for f, h in freeze["code"].items())
    assert want["head"] == read("base-build")["head"]
    groups = []
    for j in film["jobs"]:
        if not j["finished"]:
            continue
        static = j["surface_history"]
        valid = want["still" if static else "moving"]
        hist = {n: 0 for n in valid}
        for x in j["counters"]:
            if x["kind"] == "observed":
                for n, c in x["hist"].items():
                    hist[int(n)] += c
            else:
                assert x["kind"] == "guide" and x["hist"] == {"4": 320 * 180}
        pixels = 20 * 1920 * 1080
        paths = sum(n * c for n, c in hist.items())
        assert sum(hist.values()) == pixels
        assert paths + 20 * 320 * 180 * 4 == j["paths"]
        groups.append(
            dict(
                first=j["first"],
                still=static,
                spp=j["paths"] / pixels,
                density=" ".join(f"{n}={c}" for n, c in hist.items()),
                elapsed=j["seconds"],
            )
        )
    assert [j["first"] for j in groups] == list(range(0, 240, 20))
    g.store(k + "-sampling.csv", groups, verify)
    return groups


def evaluate(k, verify=False):
    groups = controls(k, verify)
    refs = references(k, True)
    raw = stages14.archive(k, verify)
    errors = []
    for i in stages14.samples:
        for arm in ("base", "new"):
            tag = k + ("-64" if arm == "base" else "")
            observed = q.table(docs / (tag + "-observed.csv"))
            frame = unpack(docs / (tag + ".mp4"), i)
            assert sha256(frame.tobytes()).hexdigest() == next(
                a["decoded_sha"] for a in observed if int(a["frame"]) == i
            )
            for stage, pixels in (("source", raw[i, arm]), ("decoded", frame)):
                y = g.assess6.luma(refs[i].astype("f"))
                delta = g.assess6.luma(pixels.astype("f")) - y
                fields = dict(frame=i, arm=arm, stage=stage)
                errors.append(
                    dict(
                        **fields,
                        region="center",
                        edges="",
                        mae=g.avg(abs(delta[g.box])),
                        edge_mae="",
                        gradient="",
                    )
                )
                for d in detail(k, i, refs[i], pixels):
                    errors.append(dict(**fields, **d))
    g.store(k + "-detail.csv", errors, verify)
    areas = {}
    for (scene, i), regions in boxes.items():
        if k != scene:
            continue
        for name in regions:
            metric = [
                x for x in errors if x["frame"] == i and x["region"] == name and x["stage"] == "decoded"
            ]
            a, b = metric
            assert a["arm"] == "base" and b["arm"] == "new" and a["edges"] == b["edges"] > 0
            areas[name] = b["edge_mae"] <= a["edge_mae"]
            print(k, name, a["edge_mae"], b["edge_mae"], areas[name])
    (perf,) = q.table(docs / (k + "-result.csv"))
    assert abs(mean(gp["spp"] for gp in groups) - float(perf["avg_spp"])) < 1e-7
    data = {(x["group"], x["method"]): x for x in q.table(docs / (k + "-quality.csv"))}

    def compare(group, field, ratio=False):
        b, n = [float(data[group, arm][field]) for arm in ("base", "new")]
        return n / b if ratio else n - b

    differences = {
        f"{cohort}_{name}": compare(cohort, name, name == "tmae")
        for cohort in ("main", "extra")
        for name in ("psnr", "ssim", "tmae")
    }
    zero = all(differences[f"{cohort}_psnr"] >= 0 for cohort in ("main", "extra"))
    passed = perf["accepted"] == "True" and all(areas.values())
    result = dict(
        scene=k,
        passed=passed,
        strict_psnr=zero,
        strict_all=passed and zero,
        base=float(perf["base"]),
        wall=float(perf["wall"]),
        speed=float(perf["speed"]),
        avg_spp=float(perf["avg_spp"]),
        motion_safe_groups=sum(not x["still"] for x in groups),
        continuous=perf["continuous"],
        global_gate=perf["accepted"],
        edge_gate=all(areas.values()),
        areas=" ".join(f"{r}={ok}" for r, ok in areas.items()),
        center=compare("gate", "roi"),
        **differences,
    )
    print(result, flush=True)
    g.store(k + "-verdict.csv", [result], verify)


if __name__ == "__main__":
    for k in [key for key in sys.argv[1:] if key in keys] or keys:
        evaluate(k, "--verify" in sys.argv)
