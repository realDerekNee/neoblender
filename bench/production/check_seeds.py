"""Repeat the two qualifying 360px settings, keeping both references frozen."""

import argparse
import csv
import statistics as stats
from pathlib import Path

from PIL import Image
from score import ROOT, quality, read, sheet


def compare(out):
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    panels = []
    for name, spp in [("monster", 32), ("fur", 16)]:
        d = ROOT / name
        for seed in [42, 7, 83]:
            folder = d / ("r5" if seed == 42 else "check" + str(seed))
            record = dict(scene=name, seed=seed)
            cols = []
            for e, n in [("neo", spp), ("cycles", 32)]:
                file = folder / f"{e}_{n}"
                j = read(file.with_suffix(".json"))
                assert j["seed"] == seed and j["seeds"] == [seed] * 4 and j["runs"] == 4
                im = Image.open(file.with_suffix(".png"))
                ref = Image.open(d / "r5" / f"{e}_1024r.png")
                q = quality(im, ref)
                ms = stats.median(j["ms"][1:])
                cols.append((im, f"{n} spp · {ms:.1f} ms"))
                for k, v in zip(("spp", "warm_ms", "psnr", "ssim", "detail"), [n, ms, *q]):
                    record[e + "_" + k] = v
            record["own_gate"] = all(
                record["neo_" + k] >= record["cycles_" + k] for k in ("psnr", "ssim", "detail")
            )
            record["time_ratio"] = record["cycles_warm_ms"] / record["neo_warm_ms"]
            print(name, seed, record["own_gate"], round(record["time_ratio"], 3))
            rows.append(record)
            panels.append(cols)
    with (out / "seeds.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summary = []
    for i in range(3):
        a, b = rows[i], rows[i + 3]

        def text(r):
            return "通过" if r["own_gate"] else "未通过"

        summary.append(
            (
                f"种子 {a['seed']}   /   自身收敛门槛    Monster {text(a)}    ·    牛毛{text(b)}",
                panels[i] + panels[i + 3],
            )
        )
    sheet(
        out / "seeds.png",
        summary,
        "第 5 轮   /   更换采样种子复测",
        ["怪物   NeoBlender", "怪物   Cycles", "牛毛   NeoBlender", "牛毛   Cycles"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    compare(parser.parse_args().out)
