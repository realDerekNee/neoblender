"""A fixed setting against six sets of independent Cycles seeds. No historical times."""

import sys
from pathlib import Path
from statistics import median

import numpy as np
import product_metal as pm
from paired_pacing import save
from physics_r2_report import FG, GOLD, MINT, SOFT, canvas, read
from product_linear import image, load
from trace_cycles import verify
from trace_halo import LENS
from trace_plate import diagnostic, plate
from trace_portable import errors, sums


def references(root, rounds=(70, 90, 102, 104, 112, 113)):
    seen = set()
    proof = None
    for n in rounds:
        d = root / f"round{n}/cycles"
        plan = load(d / "plan.json")
        actual = verify(d, plan)
        for k, c in plan["cases"].items():
            if not k.startswith("phone_dark_"):
                continue
            run = actual[k]
            s = c["seed"]
            assert s == run["settings"]["seed"] and s not in seen
            seen.add(s)
            info = [
                {key: v for key, v in job.items() if key != "seed"}
                for job in (c, run["settings"])
            ]
            info += [
                plan["cycles"],
                *[run[key] for key in ("devices", "version", "view", "lens", "shape")],
            ]
            if proof is None:
                proof = info
            assert info == proof
            path = d / (k + ".f32")
            yield n, s, pm.digest(path), image(path, 1280, 720).astype(float)
    assert len(seen) == 3 * len(rounds)


def group(d, mode):
    return [r for r in read(d / "hot.csv") if r["mode"] == mode]


def main(root):
    dest = root / "round113"
    selected = load(dest / "batch.json")["primary"]
    assert selected == load(dest / "selection.json")[0]["mode"]
    sources = []
    cmp = []
    signature = None
    for n in (112, 113):
        d = root / f"round{n}"
        batch = load(d / "batch.json")
        speed = read(d / "speed.csv")
        price = next(r for r in speed if r["mode"] == selected)
        for r in read(d / "seed.csv"):
            if r["mode"] != selected:
                continue
            s = int(r["seed"])
            before = group(d, "refGuard")
            hot = group(d, selected)
            for v in [before, hot]:
                assert len(v) == 9

            def runs(a, s=s):
                return [float(v["ms"]) for v in a if int(v["seed"]) == s]

            t = runs(hot)
            old = runs(before)
            cy = float(r["cy_ms"])
            name = f"{selected}_{s}"
            job = next(j for j in batch["jobs"] if j["mode"] == name)
            sig = (batch["sha"], job["settings"], job["spp"], job["w"], job["scene"])
            if signature is None:
                signature = sig
            assert sig == signature
            folder = d / r["scene"] / name
            assert r["hash"] == pm.digest(folder / "linear.f32")
            sources.append(
                (n, r, image(folder / "linear.f32", 1280, 720).astype(float))
            )
            cmp.append(
                {
                    "round": n,
                    "seed": s,
                    "mode": selected,
                    "cycles": cy,
                    "guard": median(old),
                    "neo": median(t),
                    "max": max(t),
                    "pass": sum(x <= 100.7 for x in t),
                    "ratio": cy / median(t) if price["qualified"] == "True" else "",
                    "ratio_worst": cy / max(t) if price["qualified"] == "True" else "",
                    "versus_guard": median(old) / median(t),
                    "energy": r["bias_pct"],
                    "nrmse": r["raw_pct"],
                }
            )
    assert len(sources) == len(cmp) == 6
    records = []
    average = np.zeros((176, 176, 3), float)
    for b, t, h, y in references(root):
        average += y[LENS] / 18
        for n, r, x in sources:
            a = sums(x, y)
            e, q = errors(a)
            if b == n and t == int(r["seed"]):
                assert (
                    abs(q - float(r["raw_pct"])) < 1e-6
                    and abs(e - float(r["bias_pct"])) < 1e-6
                )
            records.append(
                {
                    "round": n,
                    "mode": r["mode"],
                    "seed": r["seed"],
                    "ref_round": b,
                    "ref_seed": t,
                    "nrmse": q,
                    "energy": e,
                    "ok": abs(e) <= 2 and q <= 6,
                    "margin": abs(e) <= 1.5 and q <= 5.6,
                    "total": a[0],
                    "target": a[1],
                    "squared_error": a[2],
                    "reference_power": a[3],
                    "hash": r["hash"],
                    "reference_hash": h,
                }
            )
    assert len(records) == 108
    save(dest / "historic.csv", records)
    save(dest / "six.csv", cmp)
    m = plate(average)
    spots = []
    for n, r, x in sources:
        s = r["seed"]
        path = root / f"round{n}/phone_dark/refGuard_{s}/linear.f32"
        before = image(path, 1280, 720)[LENS]
        spots.append(diagnostic(before, average, m, s, "refGuard"))
        spots.append(diagnostic(x[LENS], average, m, s, r["mode"]))
    save(dest / "common_plate.csv", spots)
    print(
        "all",
        sum(t["ok"] for t in records),
        sum(t["margin"] for t in records),
        max(t["nrmse"] for t in records),
        max(abs(t["energy"]) for t in records),
    )
    print("hot", sum(t["pass"] for t in cmp), max(t["max"] for t in cmp))
    for v in cmp:
        print(
            v["seed"],
            *[
                round(float(v[k]), 3) if v[k] != "" else "-"
                for k in ("cycles", "neo", "max", "ratio", "energy", "nrmse")
            ],
        )
    w = 1600
    p, draw, txt = canvas(w, 903)
    txt(34, 50, f"手机   /   同一设置的六颗种子     {selected}", 36, FG, True)
    txt(w - 30, 50, "上半为筛选，下半为独立复测", 23, SOFT, anchor="rm")
    grp = [r for n in (112, 113) for r in group(root / f"round{n}", selected)]
    x0 = min(75, int(min(float(t["ms"]) for t in grp) // 5) * 5)
    x1 = max(110, int(max(float(t["ms"]) for t in grp) // 5) * 5 + 10)

    def px(t):
        return 246 + 758 * (float(t) - x0) / (x1 - x0)

    for x, label in [
        (29, "种子"),
        (1113, "中位 ms"),
        (1278, "最慢 ms"),
        (1440, "线性误差"),
    ]:
        txt(x, 123, label, 21, SOFT)
    for j in range(x0, x1 + 1, 5):
        draw.line((px(j), 148, px(j), 788), fill="#304051")
        txt(px(j) + 14, 123, str(j), 18, SOFT, anchor="rm")
    draw.line((px(100.7), 148, px(100.7), 788), fill=GOLD, width=3)
    for i, r in enumerate(cmp):
        y = 203 + 107 * i
        times = sorted(float(v["ms"]) for v in grp if int(v["seed"]) == r["seed"])
        assert len(times) == 3
        txt(30, y, str(r["seed"]), 28, FG, True)
        draw.line((px(times[0]), y, px(times[-1]), y), fill=SOFT, width=3)
        for j, v in enumerate(times):
            x = px(v)
            py = y + (j - 1) * 8
            draw.ellipse(
                (x - 10, py - 10, x + 10, py + 10),
                fill=MINT if v <= 100.7 else GOLD,
                outline="#101924",
                width=2,
            )
        for loc, key in [(1113, "neo"), (1278, "max"), (1440, "nrmse")]:
            txt(
                loc,
                y,
                f"{float(r[key]):.2f}" + ("%" if key == "nrmse" else ""),
                26,
                MINT if key == "max" and float(r[key]) <= 100.7 else FG,
                True,
            )
    draw.line((28, 468, w - 28, 468), fill="#587184", width=2)
    txt(
        32,
        849,
        "竖线是固定 100.7 ms。每点为一次热帧，线性误差来自同批、同种子 Cycles Metal 128 成片。",
        22,
        SOFT,
    )
    p.save(dest / "six.png")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
