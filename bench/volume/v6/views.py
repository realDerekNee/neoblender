"""Labelled checks after the anonymous test. No conversion of source RGB values."""

from pathlib import Path
import csv, sys
from evidence import plate
from references import names, base, root, key
import plates
from plates import labels, regions, row


def make(out, tag):
    version = "../vol6/" + tag
    plates.film = base / "edition"
    with (out / "quality.csv").open() as f:
        quality = list(csv.DictReader(f))
    for n in names:
        ref = root / "hero" / n / "reference-2048.png"
        cur = base / version / n / "035.png"
        rows = [row(n, cur, ref, b) for b in regions[n]]
        headings = ["第五轮    /    冻结版", "第六轮    /    修复版", "Cycles    /    2048 spp"]
        plate(
            out / (n + "-200.png"),
            labels[n] + "    /    第 36 帧",
            "1920 × 1080 同帧局部    ·    200% 最近邻    ·    未调色",
            headings,
            rows,
            (640, 356),
        )
        plate(
            out / (n + "-full.png"),
            labels[n] + "    /    第 36 帧",
            "左右各保留 1920 × 1080 原始像素。相同输入与相机。",
            ["NeoBlender    /    第六轮", "Cycles    /    2048 spp"],
            [
                [
                    (cur, "Metal  +  OIDN", None),
                    (ref, "8 × 256 spp    ·    线性合成后 AgX    ·    无降噪", None),
                ]
            ],
        )
        q = sorted([r for r in quality if r["scene"] == n], key=lambda r: -abs(float(r["worst"])))
        assert len(q) == 13
        views = []
        for r in q[:3]:
            i = int(r["frame"])
            x = max(0, min(1600, int(r["x"]) - 154))
            y = max(0, min(902, int(r["y"]) - 83))
            p = base / version / n / f"{i-1:03d}.png"
            caption = f"第六轮  {r['channel']}   {float(r['worst']):+.2f}   /   255"
            views.append(row(n, p, root / "hero" / key(n, i) / "reference-2048.png", (x, y, caption)))
        plate(
            out / (n + "-worst.png"),
            labels[n] + "    /    偏差最大的三帧",
            "第六轮对 Cycles    ·    按 12 × 12 区域的最大单通道均值差排序    ·    200% 最近邻",
            headings,
            views,
            (640, 356),
        )


if __name__ == "__main__":
    make(Path(sys.argv[1]), sys.argv[2])
