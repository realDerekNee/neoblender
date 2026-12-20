"""Fail closed on partial measurements, lost pairs or mismatched image controls."""

import sys
from collections import Counter
from pathlib import Path
from statistics import median

from physics_r2_report import read
from trace_projects163 import draw_id, pm
from trace_score161 import dump, load, save

DIRECTIONS = {"AB", "BA"}


def native(d):
    p = load(d / "batch.json")
    frames = []
    settings = set()
    for i, s in enumerate(p["seeds"]):
        for arm in p["order"][i]:
            f = d / draw_id(s, i, arm)
            done = load(f / "done.json")
            n = load(f / "trace/result.json")
            post = load(f / "post/result.json")
            t = d / done["ticket"]
            cap = load(t / "capture.json")
            depth = cap["camera"][6][0]
            pending = n["width"] * n["height"] * 64 * (max(0, min(int(depth), 8)) + 1)
            deferred = (
                not n["scattering"]
                and 0 <= depth <= 8
                and int(depth) == depth
                and pending <= 768 << 20
            )
            wave = (
                n["scattering"]
                and 1 <= depth <= 8
                and int(depth) == depth
                and n["width"] * n["height"] <= 3000000
            )
            assert deferred == any(x > 0.0 for x in n["resolve_ms"])
            settings.add(
                (
                    cap["frame"],
                    str(cap["stats"]),
                    str(cap["camera"]),
                    n["width"],
                    n["height"],
                    n["spp"],
                    n["sample_group"],
                    n["stages"],
                    n["ribbon"],
                    n["shared_filter"],
                    n["max_registers"],
                    n["query"],
                    n["cycles_directional"],
                )
            )
            st = load(f / "trace/stats.json")
            for j, ms in enumerate(done["ms"]):
                gpu = n["trace_ms"][j]
                shadow = n["resolve_ms"][j]
                assert 0 <= shadow <= gpu
                frames.append(
                    {
                        "scene": p["scene"],
                        "seed": s,
                        "pair": i,
                        "arm": arm,
                        "order": p["order"][i],
                        "ticket": t.name,
                        "hostname": n["device"],
                        "frame": j,
                        "hot": bool(j),
                        "spp": p["spp"],
                        "ms": ms,
                        "trace_wall": n["ms"][j],
                        "gpu_busy": gpu,
                        "gpu_resolve": shadow,
                        "gpu_other": gpu - shadow,
                        "handoff": n["handoff_ms"][j],
                        "post": post["rows"][j]["ms"],
                        "deferred": deferred,
                        "wave": wave,
                        "depth": depth,
                        "indirect": cap["camera"][8][1],
                        "pending_bytes": pending,
                        "peak": st["peak"],
                        "trace_setup": n["prep_ms"],
                        "raw_sha": done["film"][j],
                        "sha": post["rows"][j]["sha"],
                    }
                )
    assert len(settings) == 1 and len(frames) == 36
    save(d / "native.csv", frames)
    delta = []
    for i in range(6):

        def middle(arm, key, i=i):
            return median(
                v[key]
                for v in frames
                if v["hot"] and v["pair"] == i and v["arm"] == arm
            )

        delta.append(
            {
                "pair": i,
                "seed": p["seeds"][i],
                "order": p["order"][i],
                **{
                    k: middle("B", k) - middle("A", k)
                    for k in (
                        "ms",
                        "trace_wall",
                        "gpu_busy",
                        "gpu_resolve",
                        "gpu_other",
                        "handoff",
                        "post",
                    )
                },
            }
        )
    save(d / "costs.csv", delta)
    print({k: round(median(v[k] for v in delta), 3) for k in list(delta[0])[3:]})


def admit(s, rows, arms, draws):
    n = int(s["pairs"])
    if s.get("source", "measured") != "measured" or any(
        r.get("source", "measured") != "measured" for r in arms
    ):
        raise ValueError("Diagnostic or historical timing is not eligible")
    if (len(rows), len(arms), len(draws)) != (n, n * 2, n * 2) or n not in (3, 6):
        raise ValueError("Missing observations")
    assert len({x["seed"] for x in rows}) == 3
    roles = Counter((x["pair"], x["seed"], x["arm"]) for x in arms)
    assert roles == Counter((x["pair"], x["seed"], x["arm"]) for x in draws)
    assert roles == Counter((x["pair"], x["seed"], a) for x in rows for a in "AB")
    assert {x["order"] for x in rows} == DIRECTIONS
    for r in rows:
        paired = [a for a in arms if a["pair"] == r["pair"]]
        assert len(paired) == 2 and len({z["owner"] for z in paired}) == 1
        assert all(a["order"] == r["order"] for a in paired)
    rng = []
    for seed in sorted({x["seed"] for x in rows}):
        z = [r for r in rows if r["seed"] == seed]
        if n == 6:
            assert {v["order"] for v in z} == DIRECTIONS
        rng.append(median(float(v["pct"]) for v in z))

    def percentage(order=None):
        return median(float(v["pct"]) for v in rows if not order or v["order"] == order)

    ok = max(percentage(), percentage("AB"), percentage("BA")) < 0
    assert ok == (s["stable"] == "True")
    same = (
        all(str(r["drift"]) in ("", "0", "0.0", "False") for r in arms)
        and int(s["changed_on_repeat"]) == 0
    )
    expected = 1 if s.get("scene") in {"junk", "spring"} else 3
    if any(int(r["controls"]) != expected for r in draws):
        raise ValueError("Missing or extra quality controls")
    n_ok = sum(
        int(r["passes"]) == int(r["controls"]) and r["local"] == "True" for r in draws
    )
    assert n_ok == int(s["passes"]) and len(draws) == int(s["tested"])
    valid = ok and same and n_ok == len(draws)
    assert valid == (s["ready"] == "True")
    out = s | {
        "seed_min": min(rng),
        "seed_max": max(rng),
        "positive_seeds": sum(delta < 0 for delta in rng),
        "sampler_stable": same,
    }
    for a in "AB":
        aa = [v for v in draws if v["arm"] == a]
        out[a + "_energy"] = max(abs(float(v["bias_pct"])) for v in aa)
        out[a + "_rgb"] = max(float(v["worst_pct"]) for v in aa)
        out[a + "_peak_noise"] = max(float(v["noise_pct"]) for v in aa)
        out[a + "_min_control"] = min(float(v["min_control"]) for v in aa)
        out[a + "_successful"] = sum(int(v["passes"]) for v in aa)
        out[a + "_tests"] = sum(int(v["controls"]) for v in aa)
        out[a + "_local"] = sum(v["local"] == "True" for v in aa)
    return out


def visible(d):
    path = d / "review.json"
    if not path.exists():
        return False
    receipt = load(path)
    expected = [
        "cases.csv",
        "review.csv",
        *[f"detail-{s}.png" for s in (1877, 7937, 16381)],
    ]
    return (
        receipt.get("detail_200pct") is True
        and bool(receipt.get("observations"))
        and all(
            (d / f).is_file() and receipt.get("hashes", {}).get(f) == pm.digest(d / f)
            for f in expected
        )
    )


def all_scenes(root):
    rows = []
    files = {}
    for n in (162, 163, 164):
        d = root / f"round{n}"
        for f in ("summary", "quality", "cases", "pairs"):
            files[f"{n}/{f}.csv"] = pm.digest(d / (f + ".csv"))
        for r in read(d / "summary.csv"):
            if r.get("source", "measured") != "measured" or not int(r["tested"]):
                assert r["ready"] == "False"
                rows.append(r | {"stable": "False"})
                continue
            rows.append(
                admit(
                    r,
                    *(
                        [a for a in read(d / (f + ".csv")) if a["scene"] == r["scene"]]
                        for f in ("pairs", "cases", "quality")
                    ),
                )
            )
    assert Counter(r["scene"] for r in rows) == Counter(
        ["spring", "junk", "phone_dark", "perfume_glass", "classroom", "monster"]
    )
    d = root / "round162"
    item = next(r for r in rows if r["scene"] == "perfume_glass")
    item["detail_200pct"] = visible(d)
    if (d / "review.json").exists():
        files["162/review.json"] = pm.digest(d / "review.json")
    if not item["detail_200pct"]:
        item["ready"] = "False"
    cols = list(dict.fromkeys(k for r in rows for k in r))
    save(
        d / "admission.csv",
        [
            {k: v.get(k, "measured" if k == "source" else "") for k in cols}
            for v in rows
        ],
    )
    dump(
        d / "decision.json",
        {
            "default": all(r["ready"] == "True" for r in rows),
            "passes": [r["scene"] for r in rows if r["ready"] == "True"],
            "ordered_speed": [r["scene"] for r in rows if r["stable"] == "True"],
            "proof": files,
            "glass_detail": item["detail_200pct"],
            "excluded": {
                r["scene"]: r["source"]
                for r in rows
                if r.get("source", "measured") != "measured"
            },
        },
    )


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    n = int(sys.argv[2])
    if n == 162:
        all_scenes(root)
    else:
        native(root / f"round{n}")
