"""Reproducible contact sheets, with no resampling of stills or individual grades."""

from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import sys
from score import metrics, pixels, root


def font(sz, bold=False):
    return ImageFont.truetype("/System/Library/Fonts/Hiragino Sans GB.ttc", sz, index=int(bold))


def board(out, title, sub, headers, rows):
    w, h = Image.open(rows[0][1][0][0]).size
    nw = 48 + (w + 12) * len(headers) - 12
    nh = 142 + (h + 78) * len(rows)
    im = Image.new("RGB", (nw, nh), "#0e1117")
    g = ImageDraw.Draw(im)

    def label(x, y, txt, size, bold=False, col="#ecf0f4"):
        g.text((x, y), txt, font=font(size, bold), fill=col)

    label(24, 17, title, 27, True)
    label(24, 60, sub, 15, False, "#a2b0c2")
    for i, header in enumerate(headers):
        label(24 + i * (w + 12), 100, header, 18, True, "#8de6cf")
    for j, (name, row) in enumerate(rows):
        top = 138 + j * (h + 78)
        target = pixels(row[-1][0])
        for i, (path, tag) in enumerate(row):
            x = 24 + i * (w + 12)
            pic = Image.open(path).convert("RGB")
            assert pic.size == (w, h)
            im.paste(pic, (x, top))
            label(x, top + h + 8, name + "   /   " + tag, 15, True)
            if i < len(headers) - 1:
                m = metrics(pixels(path), target)
                info = f"{m['psnr']:.2f} dB    SSIM {m['ssim']:.4f}    细节 {m['detail']:.2f} dB"
            else:
                info = "同机位  ·  AgX  ·  无降噪"
            label(x, top + h + 34, info, 14, False, "#a2b0c2")
    im.save(out)


def row(n, label, spec):
    return label, [(root / tag / f"{n}_{s}spp.png", str(s) + " spp") for tag, s in spec + [("cyhi", 4096)]]


if __name__ == "__main__":
    out = Path(sys.argv[1])
    board(
        out / "r1.png",
        "01    /    光锥内取样",
        "Apple M5 Max    ·    384 × 216    ·    固定 16 spp    ·    右列为所有打分共用的 Cycles 参考",
        ["229325e 原路径", "新路径", "Cycles", "Cycles 参考"],
        [
            row(n, label, [("base", 16), ("r1", 16), ("cy0", 16)])
            for n, label in [("beam", "聚光灯"), ("haze", "面光灯")]
        ],
    )
    if (root / "cy1/liquid_64spp.png").exists():
        board(
            out / "r2.png",
            "02    /    局部介质",
            "相同场景数据    ·    384 × 216    ·    三列均为 64 spp    ·    产品玻璃用内置发光板照明",
            ["NeoBlender + Metal NN", "NeoBlender + OIDN", "Cycles + OIDN", "Cycles 参考"],
            [
                row(n, label, [("r2nn", 64), ("r2q", 64), ("cy1", 64)])
                for n, label in [("smoke", "非均匀烟"), ("liquid", "瓶内介质")]
            ],
        )
    board(
        out / "r3.png",
        "03    /    面光与窗格",
        "384 × 216    ·    上排比较面光取样策略，下排比较太阳光穿过真实窗格后的散射与遮挡",
        ["NeoBlender  A", "NeoBlender  B", "Cycles", "Cycles 参考"],
        [
            (
                "面光",
                [
                    (root / "base/haze_64spp.png", "原采样 64 spp"),
                    (root / "r3/haze_64spp.png", "新采样 64 spp"),
                    (root / "cy0/haze_64spp.png", "64 spp"),
                    (root / "cyhi/haze_4096spp.png", "4096 spp"),
                ],
            ),
            (
                "窗格",
                [
                    (root / "r3nn/window_16spp.png", "NN 16 spp"),
                    (root / "r3nn/window_64spp.png", "NN 64 spp"),
                    (root / "cy1/window_64spp.png", "OIDN 64 spp"),
                    (root / "cyhi/window_4096spp.png", "4096 spp"),
                ],
            ),
        ],
    )
    board(
        out / "glass.png",
        "玻璃    /    关闭介质后再比一次",
        "固定玻璃、机位和内置灯板    ·    两行各用同一场景的 Cycles 4096 spp 参考",
        ["NeoBlender 原始图", "NeoBlender + OIDN", "Cycles 参考"],
        [
            row(n, label, [("glassref", 512), ("glassmed", 128)])
            for n, label in [("clear", "无介质"), ("liquid", "有介质")]
        ],
    )
