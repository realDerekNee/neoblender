"""Post hoc diagnostics only. This never renders, selects, scores or replaces a frame."""

from review10 import shots, ink, white, gold, teal, rose, muted, encoder, label
from grade10 import read, p, frames, g, table, new, reg
from PIL import Image, ImageDraw
import sys


def screen(key):
    changes = table(p / f"{key}-movement.csv")
    residuals = table(p / f"{key}-residual.csv")
    rows = []
    for f in range(1, 239):
        x, y = changes[f - 1 : f + 1]
        assert int(x["frame"]) == f
        left, right = [min(float(x[k]), float(y[k])) for k in ("base", "new")]
        if max(left, right) > max(2, 1.3 * min(left, right)):
            rows.append(
                dict(
                    scene=key,
                    frame=f,
                    larger="base" if left > right else "guard",
                    base_in=x["base"],
                    base_out=y["base"],
                    guard_in=x["new"],
                    guard_out=y["new"],
                    raw_match=residuals[f]["raw_match"],
                    route=residuals[f]["route"],
                    ydiff_gt8=float(residuals[f]["over_8"]) / (1920 * 1080),
                )
            )
    return rows


def reel():
    with encoder(p / "flashes.mp4") as proc:
        for key, f in [("grove", 165), ("carom", 106)]:
            a = read(key + "-64.json")
            b = read(key + ".json")
            ga, gb = (obj["groups"][f // 20] for obj in [a, b])
            assert gb["route"] == "stock"
            assert ga["encoded"]["frames"][f % 20]["sha"] != gb["encoded"]["frames"][f % 20]["sha"]
            images = {}
            for i, pair in enumerate(
                zip(frames(p / f"{key}-64.mp4"), frames(p / f"{key}.mp4"), strict=True)
            ):
                if f - 7 <= i <= f + 7:
                    images[i] = [Image.fromarray(x) for x in pair]
            values = table(p / f"{key}-movement.csv")
            side = int(key == "grove")
            extra = shots[key]
            for i, pair in images.items():
                canvas = Image.new("RGB", (1920, 1080), ink)
                d = ImageDraw.Draw(canvas)
                label(d, (24, 39), "NEOBLENDER   /   10     FLASH CHECK", 26, white, bold=True, mono=True)
                label(d, (710, 38), extra[2] + "   /   逐帧渲染的单帧亮度跳变", 24, white, bold=True)
                label(d, (1896, 38), f"0.125x     F{i:03} / 239", 22, white, mono=True, right=True)
                d.line((24, 72, 1896, 72), "#334857", 3)
                d.line((24, 72, 24 + round(1872 * (i - f + 7) / 14), 72), teal, 3)
                for col, im in enumerate(pair):
                    x = 24 + 944 * col
                    label(
                        d,
                        (x, 106),
                        ("原版对照" if not col else "自动回退") + "   /   64 spp",
                        25,
                        [gold, teal][col],
                        bold=True,
                    )
                    dy = float(values[i - 1][("base", "new")[col]])
                    label(
                        d,
                        (x + 928, 106),
                        f"相邻帧亮度变化    {dy:.2f}",
                        22,
                        rose if side == col and i == f else white,
                        right=True,
                    )
                    canvas.paste(im.resize((928, 522), Image.Resampling.LANCZOS), (x, 139))
                    if col == side and i == f:
                        d.rectangle((x, 139, x + 927, 660), outline=rose, width=4)
                label(
                    d,
                    (24, 702),
                    ("右侧回退片" if side else "左侧原版对照") + "   /   前一帧、异常帧、后一帧",
                    22,
                    rose,
                    bold=True,
                )
                label(d, (1896, 702), "同一程序独立运行    ·    原始帧内容已经不同", 20, muted, right=True)
                for t, j in enumerate(range(f - 1, f + 2)):
                    x = 24 + 628 * t
                    x0 = 880 if key == "grove" else 16
                    patch = (
                        images[j][side]
                        .crop((x0, 128, x0 + 924, 518))
                        .resize((616, 260), Image.Resampling.LANCZOS)
                    )
                    canvas.paste(patch, (x, 744))
                    d.rectangle((x, 744, x + 615, 1003), outline=rose if j == f else "#365261", width=2)
                    d.rectangle((x, 744, x + 102, 780), fill=ink)
                    label(d, (x + 10, 762), f"F{j:03}", 20, rose if j == f else white, mono=True)
                label(d, (24, 1046), extra[3], 19, muted)
                label(d, (1896, 1046), "下排为固定帧局部    ·    保留原输出", 19, muted, right=True)
                if i == f:
                    canvas.save(p / f"{key}-flash.png")
                proc.stdin.write(canvas.tobytes() * 8)
    assert proc.returncode == 0


if __name__ == "__main__":
    if "--clip" in sys.argv:
        reel()
    else:
        output = [row for key in new + reg for row in screen(key)]
        g.store("flashes.csv", output, "--verify" in sys.argv)
        for k in new + reg:
            print(k, [(q["frame"], q["larger"]) for q in output if q["scene"] == k][:10])
