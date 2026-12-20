"""Use a single fixed exposure on all four crops in each row."""

import sys
from pathlib import Path

import numpy as np
from physics_r2_report import FG, GOLD, MINT, SOFT, canvas, read
from product_linear import tile


def plot(d):
    data = np.load(d / "crops.npz")
    table = read(d / "all.csv")
    pic, _, txt = canvas(1460, 1518)
    txt(34, 50, "瓶底暗部    /    网格间距与局部误差", 36, FG, True)
    txt(
        1426,
        50,
        "CPU 重建    ·    同一线性输入    ·    显示曝光 +2 档",
        21,
        SOFT,
        anchor="rm",
    )
    labels = ["旧版  16 / 8", "本轮  12 / 6", "试算  14 / 7", "Cycles 8192  三张均值"]
    for j, caption in enumerate(labels):
        txt(44 + j * 358, 117, caption, 24, MINT if j == 1 else FG, True)
    for i, seed in enumerate([1877, 7937, 16381]):
        top = 152 + 441 * i
        for j, key in enumerate(["16x0.5", "12x1", "14x1", "reference"]):
            left = 44 + j * 358
            arr = data[key if key == "reference" else f"{key}_{seed}"]
            pic.paste(tile(arr * 4.0, 295, 345), (left, top))
            if j == 3:
                txt(left, top + 377, f"种子  {seed}", 23, SOFT)
                continue
            (row,) = [
                v
                for v in table
                if v["case"] == key
                and v["profile"] == "mask"
                and int(v["seed"]) == seed
            ]
            txt(left, top + 377, f"局部线性  {float(row['local_pct']):.2f}%", 21, FG)
            err = float(row["raw_pct"])
            txt(
                left,
                top + 408,
                f"相对原始均值  {err:+.3f}%",
                20,
                GOLD if abs(err) > 2 else SOFT,
            )
    txt(
        34,
        1490,
        "各列使用同一显示映射。百分比由原始线性像素计算。局部误差专看 59 × 69 像素，单独报告。",
        20,
        SOFT,
    )
    pic.save(d / "detail.png")


if __name__ == "__main__":
    plot(Path(sys.argv[1]).resolve() / "round136")
