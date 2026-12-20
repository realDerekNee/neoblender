"""Audit a two-period reversal on saved phone receipts. No GPU commands.

Run python bench/core/trace_orders.py reports/renderer-core [--plot] on the
published reports. A repeated seed counts once when estimating paired changes.
"""

import csv
import json
import math
import sys
from pathlib import Path
from statistics import mean, median
from zipfile import ZipFile

MODES = ("refPrior", "ref80e085")


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def manifest(d):
    if (d / "batch.json").is_file():
        return json.loads((d / "batch.json").read_bytes())
    with ZipFile(d / "evidence.zip") as z:
        return json.loads(z.read("batch.json"))


def series(root, n):
    d = root / f"round{n}"
    pairs = rows(d / "paired.csv")
    assert len(pairs) == 9 and len({p["seed"] for p in pairs}) == 9
    assert {int(p["group"]) for p in pairs} == set(range(n, n + 3))
    for g in range(n, n + 3):
        batch = manifest(root / f"round{g}")
        hot = rows(root / f"round{g}" / "hot.csv")
        assert len(hot) == 18
        for p in [t for t in pairs if int(t["group"]) == g]:
            s = p["seed"]
            jobs = [j for j in batch["jobs"] if str(j["seed"]) == s]
            baseline = batch["cycles_baseline"]
            assert baseline["role"] == "historical_only" and not baseline["same_lease"]
            assert p["target_sha"] == baseline["sha256"][f"phone_dark_{s}.f32"]
            order = [j["mode"].rsplit("_", 1)[0] for j in jobs]
            assert sorted(order) == sorted(MODES)
            spec = [
                {k: v for k, v in j.items() if k not in ("mode", "program")}
                for j in jobs
            ]
            assert spec[0] == spec[1]
            for mode, key in zip(MODES, ["before_ms", "after_ms"], strict=True):
                h = [r for r in hot if r["seed"] == s and r["mode"] == mode]
                assert sorted(r["run"] for r in h) == ["1", "2", "3"]
                assert math.isclose(median(float(r["ms"]) for r in h), float(p[key]))
            delta = float(p["after_ms"]) - float(p["before_ms"])
            assert math.isclose(delta, float(p["delta_ms"]))
            yield (
                s,
                {
                    "first": order[0],
                    "spec": spec[0],
                    "prior": batch["before"],
                    "baseline": baseline,
                    "delta": delta,
                    "p": p,
                },
            )


def reduce(root):
    a, b = [dict(series(root, n)) for n in [137, 142]]
    assert a.keys() == b.keys()
    result = []
    for seed, x in a.items():
        y = b[seed]
        for k in ["prior", "spec", "baseline"]:
            assert x[k] == y[k], (seed, k)
        assert x["first"] != y["first"]
        early, late = (x, y) if x["first"] == MODES[1] else (y, x)
        result.append(
            {
                "seed": seed,
                "first_round": x["p"]["group"],
                "second_round": y["p"]["group"],
                "r8_first_ms": early["delta"],
                "r8_last_ms": late["delta"],
                "balanced_ms": mean((early["delta"], late["delta"])),
                "second_minus_first_ms": (late["delta"] - early["delta"]) / 2,
                "r7_repeat": x["p"]["before_sha"] == y["p"]["before_sha"],
                "r8_repeat": x["p"]["after_sha"] == y["p"]["after_sha"],
            }
        )
    return result


def plot(table, dest):
    from physics_r2_report import FG, GOLD, MINT, SOFT, canvas

    im, draw, txt = canvas(1540, 928)
    txt(40, 52, "手机    /    交换先后顺序后，R8 比 R7 多用多少时间", 34, FG, True)
    txt(40, 116, "每颗种子各跑两次，每次取三帧中位。左侧更快，右侧更慢。", 22, SOFT)
    txt(960, 116, "●  R8 先跑", 22, MINT)
    txt(1160, 116, "●  R8 后跑", 22, GOLD)
    txt(1500, 116, "两次平均", 22, FG, True, "rm")
    unit = (
        math.ceil(
            max(abs(x[k]) for x in table for k in ["r8_first_ms", "r8_last_ms"]) / 3
        )
        or 1
    )
    for j in range(-3, 4):
        t = 724 + 171 * j
        draw.line((t, 205, t, 784), fill="#314650" if j else SOFT, width=2)
        txt(t, 177, f"{unit * j:+d} ms" if j else "0", 22, SOFT, anchor="mm")
    txt(40, 177, "种子", 22, SOFT)
    for i, item in enumerate(table):
        y = 236 + 64 * i
        txt(40, y, item["seed"], 23, FG)
        left, right = (
            round(724 + 171 * item[k] / unit) for k in ["r8_first_ms", "r8_last_ms"]
        )
        draw.line((left, y - 4, right, y + 4), fill=SOFT, width=2)
        for x, h, color in [(left, y - 4, MINT), (right, y + 4, GOLD)]:
            draw.ellipse((x - 7, h - 7, x + 7, h + 7), fill=color)
        txt(1500, y, f"{item['balanced_ms']:+.2f} ms", 23, FG, True, "rm")
    changes = [x["balanced_ms"] for x in table]
    txt(
        42,
        864,
        f"九颗配对变化中位   {median(changes):+.3f} ms     ·     {sum(x > 0 for x in changes)}/9 颗变慢     ·     同一颗只算一次",
        25,
        FG,
        True,
    )
    im.save(dest)


def main(root, chart):
    table = reduce(root)
    out = root / "round142"
    with (out / "orders.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=table[0], lineterminator="\n")
        w.writeheader()
        w.writerows(table)
    for k in ["r8_first_ms", "r8_last_ms", "balanced_ms", "second_minus_first_ms"]:
        values = [p[k] for p in table]
        print(
            k,
            "mean",
            mean(values),
            "median",
            median(values),
            "positive",
            sum(q > 0 for q in values),
        )
    for k in ["r7_repeat", "r8_repeat"]:
        print(k, sum(p[k] for p in table))
    if chart:
        plot(table, out / "orders.png")


if __name__ == "__main__":
    main(Path(sys.argv[1]), "--plot" in sys.argv[2:])
