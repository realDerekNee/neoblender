"""Two predeclared test sites, viewed at exactly 200%, with error statistics below the image."""

from crops8 import *
import csv


def examine(tag, out, cap, minimum):
    hist = past / "tiers/take"
    rows = []
    table_rows = []
    w, h = 256, 154
    for scene, n, x, y in (("瓶肩", "perfume", 696, 384), ("凹月", "crescent", 792, 732)):
        ref = hero(n, 36)
        z = patch(ref, x, y, 12, 12)
        row = []
        sources = [
            ("r7", hist / n / "035.png"),
            ("aligned", base / "matched/study" / n / "035.png"),
            (tag, base / tag / "study" / n / "035.png"),
            ("cycles", ref),
        ]
        for label, p in sources:
            radius = patch(p, x, y, 12, 12)
            diff = radius - z
            bias = diff.mean((0, 1))
            rmse = np.sqrt(np.mean(diff**2))
            table_rows.append(
                dict(
                    scene=n,
                    x=x,
                    y=y,
                    engine=label,
                    red=radius[..., 0].mean(),
                    ref_red=z[..., 0].mean(),
                    delta_red=bias[0],
                    delta_green=bias[1],
                    delta_blue=bias[2],
                    rgb_rmse=rmse,
                    path=p,
                )
            )
            if label == "aligned":
                continue
            a, b = x + 6 - w // 2, y + 6 - h // 2
            image = patch(p, a, b, w, h)
            f = work / f"{n}-{label}-detail.png"
            Image.fromarray(image.astype("uint8")).resize((2 * w, 2 * h), Image.Resampling.NEAREST).save(f)
            desc = (
                f"{scene}    /    红 {bias[0]:+.2f}    ·    RGB 误差 {rmse:.2f}"
                if label != "cycles"
                else f"参考    /    ({x}, {y})    12 × 12"
            )
            row.append((f, desc, None))
        rows.append(row)
    table(out / "proof" / "sites.csv", table_rows)
    plate(
        out / "glass-200.png",
        "两处玻璃反光    /    200% 原图",
        "第 36 帧    ·    裁切中心 12 × 12 像素    ·    红通道有符号均差和 RGB 均方根误差，单位为 8 位色阶",
        ["第七轮    /    移植前", "第八轮    /    相机光线采样", "Cycles    /    2048 spp"],
        rows,
        (2 * w, 2 * h),
    )


if __name__ == "__main__":
    examine(sys.argv[1], Path(sys.argv[2]), 1792, 144)
