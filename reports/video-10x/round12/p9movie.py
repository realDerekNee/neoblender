"""Synchronized measurement reel. No motion interpolation. The tail shows RGB residual magnitude."""

from pathlib import Path
from zipfile import ZipFile
import json
import sys
import numpy as np
from PIL import Image, ImageDraw

p = Path(__file__).resolve().parent
sys.path.insert(0, str(p.parent / "round10"))
from review10 import label, encoder, ink, white, gold, muted, teal, rose  # noqa: E402


def data(tag, mode="candidate"):
    with ZipFile(p / "p9" / f"{tag}.zip") as z:
        return np.frombuffer(z.read(mode + ".rgba"), "u1").reshape(17, 128, 192, 4)[..., :3].copy()


def make(rev):
    src = [data("before-16"), data(rev + "-16"), data(rev + "-0"), data(rev + "-16", "reference")]
    panels = [
        ("修复前   /   半径 16", rose),
        ("局部丢弃历史   /   半径 16", teal),
        ("关闭复用   /   半径 0", gold),
        ("参考   /   256 spp", white),
    ]
    scores = json.loads((p / "p9" / (rev + ".json")).read_text())["cases"][rev + "-16"]
    counts = scores["report"]["outputs"]
    dest = p / "p9-slow.mp4"
    with encoder(dest) as enc:
        for i in range(17):
            out = Image.new("RGB", (1920, 1080), ink)
            d = ImageDraw.Draw(out)
            label(d, (46, 56), "P9    /    移动阴影与遮挡", 34, white, bold=True)
            label(
                d,
                (1870, 55),
                f"192 x 128   /   2 fps   /   F{i:02} of 16",
                24,
                muted,
                right=True,
                mono=True,
            )
            d.line((48, 100, 1872, 100), "#334857", 4)
            d.line((48, 100, 48 + round(1824 * i / 16), 100), teal, 4)
            for j, (title, col) in enumerate(panels):
                x = 48 + 464 * j
                label(d, (x, 157), title, 24, col, bold=True)
                a = src[j][i]
                out.paste(Image.fromarray(a).resize((432, 288), Image.Resampling.NEAREST), (x, 203))
                if j < 3:
                    delta = a.astype("f") - src[-1][i]
                    psnr = 20 * np.log10(255 / np.sqrt(np.mean(delta**2)))
                    label(d, (x, 534), f"{psnr:.2f} dB", 24, col, mono=True)
                    view = np.clip(abs(delta) * 6, 0, 255).astype("u1")
                    out.paste(Image.fromarray(view).resize((432, 288), Image.Resampling.NEAREST), (x, 585))
                else:
                    label(d, (x, 534), "中央区域放大   /   参考", 23, muted)
                    out.paste(
                        Image.fromarray(a[32:96, 48:144]).resize((432, 288), Image.Resampling.NEAREST),
                        (x, 585),
                    )
            n, b, _ = counts[i]["rejected_borrowed_unused"]
            label(d, (48, 935), "下排前三格显示与参考的绝对差值 ×6。亮处的误差更大。", 27, white)
            label(
                d, (48, 1004), f"首层可见采样点     局部弃用历史   {n:,}       仍在复用   {b:,}", 26, teal
            )
            label(d, (1872, 1005), "NEOBLENDER     /     R12", 22, muted, right=True, mono=True)
            if i == 3:
                out.save(p / "p9-F03.png")
            enc.stdin.write(out.tobytes() * 12)
    assert enc.returncode == 0
    print(
        "unchanged reference",
        np.array_equal(data("before-16", "reference"), src[-1]),
        "zero-radius identity",
        np.array_equal(data("before-0"), src[2]),
    )


if __name__ == "__main__":
    make(sys.argv[1])
