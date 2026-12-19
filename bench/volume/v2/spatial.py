"""Check for coherent color offsets that fine-grained reference noise can mask."""

from pathlib import Path
import sys
from PIL import Image
import numpy as np
from evidence import pixels, root, plate, table, names


def mean_color(path):
    # 160 x 90 non-overlapping patches. Include every edge pixel.
    return pixels(path).reshape(90, 12, 160, 12, 3).mean(axis=(1, 3)) * 255.0


def compare(out):
    data = []
    panels = []
    for name in ("phone", "perfume", "stage"):
        src = root / "film" / name / "035.png"
        folder = root / "hero" / name
        ref = folder / "reference-2048.png"
        x, full, a, b = map(mean_color, (src, ref, folder / "reference-1024.png", folder / "holdout.png"))
        row = [(src, names[name], None)]
        for key, u, v in [("NB vs 2048", x, full), ("A vs B", a, b), ("NB vs A", x, a), ("NB vs B", x, b)]:
            error = np.max(np.abs(u - v), axis=2)
            i, j = np.unravel_index(error.argmax(), error.shape)
            q95, q99 = np.percentile(error, [95, 99])
            data.append(
                dict(
                    scene=name,
                    pair=key,
                    patches=error.size,
                    mean=error.mean(),
                    p95=q95,
                    p99=q99,
                    worst=error.max(),
                    x=j * 12,
                    y=i * 12,
                )
            )
            if key in ("NB vs 2048", "A vs B"):
                p = root / f"{name}-{'offset' if key=='NB vs 2048' else 'noise'}.png"
                im = Image.fromarray(np.rint(np.clip(error * (255 / 8), 0, 255)).astype("uint8"))
                im.resize((640, 360), Image.Resampling.NEAREST).save(p)
                row.append(
                    (
                        p,
                        f"平均 {error.mean():.2f}     P99  {q99:.2f}     最高 {error.max():.1f}    /    x {j*12}  y {i*12}",
                        None,
                    )
                )
        panels.append(row)
    table(out / "spatial.csv", data)
    plate(
        out / "spatial.png",
        "检查局部色差    /    每格 12 × 12 像素",
        "先求各通道均值，再取差值绝对值的最大通道    ·    黑为 0，白为 8 个灰阶及以上    ·    右列用于查看参考图自身的噪声分布",
        [
            "NeoBlender    /    第 36 帧",
            "NeoBlender 与 Cycles 2048 spp 的差异",
            "两次独立 Cycles 1024 spp 间的差异",
        ],
        panels,
        (640, 360),
    )


if __name__ == "__main__":
    compare(Path(sys.argv[1]))
