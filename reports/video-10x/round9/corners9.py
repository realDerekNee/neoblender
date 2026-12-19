"""Magnify the two largest measured peripheral blind failures, no interpolation."""

from PIL import Image, ImageDraw
from review9 import p, frames, label, white, gold, teal, muted, ink, shots, encoder


def reel():
    n = 0
    with encoder(p / "edges-slow.mp4") as out:
        for key, start, xy, name in [
            ("pavilion", 0, (1456, 112), "右侧近墙"),
            ("traffic", 210, (0, 926), "左下角路面"),
        ]:
            u, v = xy
            for i, pair in enumerate(
                zip(frames(p / (key + "-64.mp4")), frames(p / (key + ".mp4")), strict=True)
            ):
                if not start <= i < start + 30:
                    continue
                sheet = Image.new("RGB", (1920, 1080), ink)
                d = ImageDraw.Draw(sheet)
                label(
                    d,
                    (24, 40),
                    "NEOBLENDER   /   09      " + shots[key][1],
                    25,
                    white,
                    mono=True,
                    bold=True,
                )
                label(d, (1420, 38), name + "    ·    四分之一速    ·    无插帧", 23, gold, right=True)
                label(d, (1896, 39), f"F{i:03}  /  239", 25, white, right=True, mono=True)
                d.line((24, 73, 1896, 73), "#384148", 3)
                d.line((24, 73, 24 + round(1872 * (i - start) / 29), 73), teal, 3)
                for j, rgb in enumerate(pair):
                    x = 24 + j * 944
                    label(
                        d,
                        (x, 111),
                        ["原版   /   64 spp", "自动选档   /   首次输出"][j],
                        25,
                        [gold, teal][j],
                        bold=True,
                    )
                    frame = Image.fromarray(rgb)
                    sheet.paste(frame.resize((928, 522), Image.Resampling.LANCZOS), (x, 143))
                    scale = 928 / 1920
                    d.rectangle(
                        (x + u * scale, 143 + v * scale, x + (u + 464) * scale, 143 + (v + 154) * scale),
                        outline=[gold, teal][j],
                        width=2,
                    )
                    label(d, (x, 695), f"局部放大 2×     ·     x {u}    y {v}", 20, muted)
                    sheet.paste(
                        frame.crop((u, v, u + 464, v + 154)).resize((928, 308), Image.Resampling.NEAREST),
                        (x, 722),
                    )
                label(d, (24, 1054), shots[key][3], 18, muted)
                label(d, (1896, 1054), "首次盲测，保留失分画面", 18, muted, right=True)
                for _ in range(4):
                    out.stdin.write(sheet.tobytes())
                    n += 1
    assert n == 240 and out.returncode == 0


if __name__ == "__main__":
    reel()
