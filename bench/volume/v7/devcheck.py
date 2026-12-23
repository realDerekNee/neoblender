"""Compare a developmental take with the original Cycles halves and raw target."""

import sys, csv, json
from slot import base
from speed import half
from references import root, key
from measure import measured
from evidence import load
from inspect_stages import patch, W
import numpy as np


def compare(tag, n):
    d = base / tag / n
    if not (d / "cost.jsonl").exists():
        return
    for v in load(d / "cost.jsonl"):
        i = int(v["name"]) + 1
        p = d / (v["name"] + ".png")
        ref = root / "hero" / key(n, i)
        if not (ref / "reference-2048.png").exists():
            continue
        s = measured(n, i, p)
        t = base.parent / "vol6/final" / n / p.name
        if not t.exists():
            t = base.parent / "vol6/final/controls" / n / p.name
        print(
            n,
            i,
            round(v["total"] / 1000, 3),
            "s",
            round(v.get("effective", v["spp"]), 2),
            "spp",
            v.get("top", ""),
            "scores",
            *[s[k] for k in ("psnr", "ssim", "detail", "outliers")],
            end=" "
        )
        if t.exists():
            a = measured(n, i, t)
            print(
                "vs r6", *[round(s[k] - a[k], 6) for k in ("psnr", "ssim", "detail", "outliers")], end=" "
            )
        if n in ("phone", "perfume", "stage"):
            print("half-detail", end=" ")
            for j in "AB":
                r = half(n, i, p, j)
                print(r["passed"], round(r["detail"] - r["other_detail"], 4), end=" ")
        if i == 36 and n in ("perfume", "crescent", "rose_feet"):
            x, y = dict(perfume=(696, 384), crescent=(792, 732), rose_feet=(1320, 852))[n]
            m = patch(p, x, y, 12, 12) - patch(ref / "reference-2048.png", x, y, 12, 12)
            print("ROI", m.mean((0, 1)).round(2), end="")
        print(flush=True)


if __name__ == "__main__":
    for n in sys.argv[2:]:
        compare(sys.argv[1], n)
