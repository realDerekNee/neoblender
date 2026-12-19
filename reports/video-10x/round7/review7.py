"""Build synchronized comparisons from the decoded deliveries. Slow motion repeats frames."""

import subprocess as sp

from PIL import Image, ImageDraw
from ship import old, p, decode
from compare import BG, WHITE, GREY, TEAL, GOLD, label

W, H = 1920, 1080
zones = [(8, 32, 888), (93, 117, 1016), (205, 229, 1144)]


def canvas(i, a, b, detail=None):
    card = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(card)
    label(d, (24, 38), "NEOBLENDER     /     RACE SPACESHIP", 24, WHITE, mono=True, bold=True)
    caption = (
        "金属高光   ·   1/4 速度   ·   无插帧"
        if detail
        else "同步播放   ·   24 fps   ·   下排为 1× 原始像素"
    )
    label(d, (1540, 36), caption, 21, GREY, right=True)
    label(d, (1896, 38), f"F{i:03}  /  239", 24, WHITE, right=True, mono=True)
    d.line((24, 72, 1896, 72), "#344050", 3)
    d.line((24, 72, 24 + round(1872 * i / 239), 72), TEAL, 3)
    for col, frame in enumerate((a, b)):
        x = 24 + 944 * col
        t = ["原版逐帧   ·   64 spp", "分层积分   ·   紧凑存储"][col]
        label(d, (x, 113), t, 26, [GOLD, TEAL][col], bold=True)
        label(
            d, (x + 928, 113), ["641.85 s", "107.29 s   /   5.98×"][col], 23, WHITE, mono=True, right=True
        )
        if detail is not None:
            crop = frame.crop((836, 306, 1764, 614))
            card.paste(crop, (x, 150))
            left = detail
            d.rectangle(
                (x + left - 836, 150 + 364 - 306, x + left - 836 + 464, 150 + 588 - 306),
                outline=GOLD,
                width=2,
            )
            label(d, (x, 492), "高光与座舱边缘", 22, GOLD)
            label(d, (x + 928, 492), "2×", 22, GREY, mono=True, right=True)
            card.paste(
                frame.crop((left, 364, left + 464, 588)).resize((928, 448), Image.Resampling.NEAREST),
                (x, 530),
            )
        else:
            card.paste(frame.resize((928, 522), Image.Resampling.LANCZOS), (x, 144))
            d.rectangle((x + 404, 144 + 148, x + 853, 144 + 297), outline=TEAL, width=2)
            card.paste(frame.crop((836, 306, 1764, 614)), (x, 689))
    note = (
        "高光变化   /   F008–031      F093–116      F205–228"
        if detail
        else "左侧为原版成功用时，右侧为该次完整交付用时"
    )
    label(d, (24, 1040), note, 19, GREY)
    label(d, (1896, 1040), "Alessandro Chiffi    /    ONdata Studio    /    CC BY", 19, GREY, right=True)
    return card


def encoder(file):
    return sp.Popen(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-s",
            "1920x1080",
            "-pix_fmt",
            "rgb24",
            "-framerate",
            "24",
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-threads",
            "4",
            "-crf",
            "14",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            file,
        ],
        stdin=sp.PIPE,
    )


def video():
    with encoder(p / "comparison.mp4") as normal, encoder(p / "slow.mp4") as slow:
        for i, (a, b) in enumerate(zip(decode(old), decode(p / "budget21.mp4"), strict=True)):
            a, b = Image.fromarray(a), Image.fromarray(b)
            frame = canvas(i, a, b)
            normal.stdin.write(frame.tobytes())
            if i == 201:
                frame.save(p / "ship-F201.png")
            for first, end, x in zones:
                if first <= i < end:
                    detail = canvas(i, a, b, x)
                    if i == 219:
                        detail.save(p / "ship-F219.png")
                    blob = detail.tobytes()
                    for _ in range(4):
                        slow.stdin.write(blob)
    assert normal.returncode == slow.returncode == 0


if __name__ == "__main__":
    video()
