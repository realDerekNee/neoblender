"""Only development frames. Pixel-exact crops are placed at 2x with no filtering."""

from pathlib import Path
from PIL import Image
from evidence import plate
from references import root, key
from slot import base
from measure import digest
import sys


def draw(tag, out):
    out.mkdir(exist_ok=True, parents=True)
    tiles = base / tag / "tiles"
    tiles.mkdir(exist_ok=True, parents=True)
    old = base.parent / "vol6/final"
    native = base / tag / "take"

    def render(filename, title, panels):
        labels = ["NeoBlender   /   第六轮", "NeoBlender   /   第七轮", "Cycles   /   2048 spp"]
        panels = [r for r in panels if (native / r[0] / f"{r[1]-1:03d}.png").is_file()]
        if not panels:
            return
        rows = []
        w, h = 236, 122
        for n, i, x, y, desc in panels:
            ref = root / "hero" / key(n, i) / "reference-2048.png"
            img = f"{i-1:03d}.png"
            row = []
            for j, p in enumerate([old / n / img, native / n / img, ref]):
                assert p.is_file(), str(p)
                with Image.open(p) as f:
                    assert f.size == (1920, 1080)
                    z = (
                        f.convert("RGB")
                        .crop((x, y, x + w, y + h))
                        .resize((w * 2, h * 2), Image.Resampling.NEAREST)
                    )
                tile = tiles / f"{n}-{i}-{x}-{y}-{j}.png"
                z.save(tile)
                note = [desc, "同机位   ·   1080p", f"x {x}    y {y}     /    {w} × {h} px"][j]
                row.append((tile, note, None))
            rows.append(row)
        target = out / (filename + ".png")
        plate(
            target,
            title,
            "开发帧    /    原始成片局部    ·    200% 最近邻    ·    三列均未调色    ·    右列无降噪",
            labels,
            rows,
            (w * 2, h * 2),
        )
        with Image.open(target) as im:
            for k, items in enumerate(rows):
                for j, (path, _, _) in enumerate(items):
                    x = 40 + j * (2 * w + 16)
                    y = 170 + k * (2 * h + 74)
                    assert im.crop((x, y, x + w * 2, y + h * 2)).tobytes() == Image.open(path).tobytes()

    render(
        "glass-200",
        "香水   /   竖边闪光与瓶肩",
        [
            ("perfume", 31, 878, 486, "F31    /    玻璃竖边"),
            ("perfume", 6, 880, 415, "F06    /    进光角变化"),
            ("perfume", 36, 585, 318, "F36    /    左肩"),
            ("perfume", 36, 1130, 345, "F36    /    右侧玻璃"),
        ],
    )
    render(
        "phone-200",
        "手机   /   镜头上缘与强反光",
        [
            ("phone", i, x, y, f"F{i:02d}   /   镜头上缘")
            for i, x, y in [(16, 770, 254), (21, 795, 189), (26, 799, 188), (31, 848, 200), (60, 922, 208)]
        ],
    )
    render(
        "stage-200",
        "舞台   /   亮烟与音箱轮廓",
        [
            ("stage", 6, 150, 80, "F06    /    透射光束"),
            ("stage", 31, 460, 820, "F31    /    低位烟雾"),
            ("stage", 36, 1312, 164, "F36    /    亮烟"),
        ],
    )
    if (native / "crescent/035.png").exists():
        render(
            "crescent-200",
            "凹月   /   下方高光与折面",
            [
                ("crescent", 36, 672, 678, "F36    /    下方高光"),
                ("crescent", 36, 637, 561, "F36    /    折面颗粒"),
            ],
        )


if __name__ == "__main__":
    draw(sys.argv[1], Path(sys.argv[2]))
