"""Labelled checks after the anonymous test. No conversion of source RGB values."""

from pathlib import Path
import csv, sys
from evidence import plate
from audit import crops
from references import names, base, root, key
import plates
from plates import labels, regions, row


def phone_failures(out, tag):
    # Keep all failed frames, showing the worse of the two directions if both fail.
    # This local view is diagnostic only, separate from the predeclared blind crops.
    with (out / "detail.csv").open() as f:
        errors = [r for r in csv.DictReader(f) if r["passed"] == "False"]
    with (out / "halves.csv").open() as f:
        margins = {
            (r["frame"], r["target"]): float(r["detail"]) - float(r["other_detail"])
            for r in csv.DictReader(f)
            if r["scene"] == "phone"
        }
    rows = []
    for i in sorted({int(r["frame"]) for r in errors}):
        r = min((r for r in errors if int(r["frame"]) == i), key=lambda a: margins[str(i), a["target"]])
        x = max(0, min(1696, int(r["peak_tile_x"]) - 100))
        y = max(0, min(952, int(r["peak_tile_y"]) - 52))
        folder = root / "hero" / key("phone", i)
        target = r["target"]
        margin = margins[str(i), target]
        ref = {"A": folder / "reference-1024.png", "B": folder / "holdout.png"}
        control = "B" if target == "A" else "A"
        images = [
            (
                base / "../vol6" / tag / "phone" / f"{i-1:03d}.png",
                f"第 {i} 帧    ·    细节差 {margin:+.3f} dB",
            ),
            (ref[control], f"对照 {control}    ·    1024 spp"),
            (ref[target], f"目标 {target}    ·    1024 spp"),
            (folder / "reference-2048.png", f"2048 spp   ·   x {x}   y {y}"),
        ]
        row_views = []
        for j, (p, caption) in enumerate(images):
            file = base / "../vol6" / f"detail-{i}-{j}.png"
            crops(p, (x, y, ""), 224, 128).save(file)
            row_views.append((file, caption, None))
        rows.append(row_views)
    if rows:
        plate(
            out / "phone-detail.png",
            "手机    /    细节分数落后的帧",
            "每帧取较差方向，居中显示额外平方误差最大的 24 × 24 区域。分数为整幅细节掩模的差值。局部 200% 最近邻。",
            ["第六轮", "Cycles   /   对照半组", "Cycles   /   目标半组", "Cycles   /   完整参考"],
            rows,
            (448, 256),
        )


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
        assert 3 <= len(q) <= 13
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
    phone_failures(Path(sys.argv[1]), sys.argv[2])
