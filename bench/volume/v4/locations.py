"""Absolute block-error map with a common scale, no change to either rendered frame."""

import sys
from pathlib import Path
import numpy as np
from PIL import Image
from compare import scenes
from pictures import labels
from regions import refs, film, base
from evidence import plate, table
from audit import rgb, blocks


def draw(out):
    values = []
    visual = []
    for n in scenes:
        p, r = film / n / "035.png", refs(n)
        diff = blocks(rgb(p) - rgb(r))
        err = abs(diff).max(axis=2)
        palette = np.array(
            [[10, 16, 24], [15, 37, 53], [32, 96, 122], [220, 125, 58], [254, 197, 79], [255, 242, 206]],
            np.float32,
        )
        scale = [0, 1, 3, 6, 10, 20]
        mapped = np.stack([np.interp(err, scale, axis) for axis in palette.T], axis=-1)
        png = base / "plates" / (n + "-map.png")
        png.parent.mkdir(exist_ok=True)
        im = Image.fromarray(mapped.astype(np.uint8))
        im.resize((640, 360), Image.Resampling.NEAREST).save(png)
        y, x, k = np.unravel_index(abs(diff).argmax(), diff.shape)
        maximum = diff[y, x, k]
        values.append(
            dict(
                scene=n,
                block_count=int(err.size),
                over3=int((err > 3).sum()),
                over6=int((err > 6).sum()),
                over10=int((err > 10).sum()),
                over20=int((err > 20).sum()),
                x=x * 12,
                y=y * 12,
                worst_channel="RGB"[k],
                signed=maximum,
            )
        )
        visual.append(
            [
                (p, labels[n], None),
                (r, f"偏差最大处   ·   x {x*12}   y {y*12}   ·   {'RGB'[k]}  {maximum:+.1f}", None),
                (png, f"差值超过 10 级   ·   {(err>10).sum():,} / {err.size:,} 块", None),
            ]
        )
    table(out / "locations.csv", values)
    for label, rows, txt in [
        ("locations", visual, "七张原图与偏差分布"),
        ("blind", visual[-2:], "新场景盲测    /    首次渲染"),
    ]:
        plate(
            out / (label + ".png"),
            txt,
            "原图等比缩小。右列按 12 × 12 区域内平均 RGB 差的最大绝对值着色。深蓝 1 级，蓝绿 3 级，橙 6 级，黄 10 级，白 20 级及以上。",
            ["NeoBlender", "Cycles    /    2048 spp", "平均偏差    /    全部场景使用同一色标"],
            rows,
            (640, 360),
        )


if __name__ == "__main__":
    draw(Path(sys.argv[1]))
