"""Compare both development choices on the same reference and the same two requested features."""

from PIL import Image, ImageDraw
import numpy as np
from compare_dev import unpack
from review14 import X, label, box, ink, white, teal, gold, muted, scenes, luma
from score14 import g, p, q, r, read, references
import sys


def run(verify):
    out = []
    target = references("attic", True)[201]
    numbers = [("独立参考    /    256 spp", target, "truth")]
    for tag in ("pilotA", "pilotB"):
        (record,) = [x for x in read(tag + "-tests")["cases"] if x["first"] == 200 and x["k"] == "attic"]
        stored = p / (tag + "-attic-F200.mp4")
        if not verify and not stored.is_file():
            with stored.open("xb") as f:
                f.write((r / (tag + "-tests/attic-200/group.mp4")).read_bytes())
        assert q.sha(stored) == record["sha"]
        pixels = unpack(stored, 1)
        if tag == "pilotB":
            assert np.array_equal(pixels, unpack(p / "attic.mp4", 201))
        numbers.append(
            ("预试 " + tag[-1] + ("    /    快档" if tag == "pilotA" else "    /    正式选档"), pixels, tag)
        )
    view = Image.new("RGB", (1920, 1024), ink)
    draw = ImageDraw.Draw(view)
    label(draw, (24, 39), "NEOBLENDER     /     R14    F201", 24, teal, mono=True, bold=True)
    label(draw, (565, 39), "望远镜     /     同一机位的采样与降噪对照", 27, white, bold=True)
    label(draw, (1896, 39), "R6      200%", 24, teal, right=True, mono=True)
    draw.line((24, 76, 1896, 76), "#344955", 3)
    for x, (title, im, tag) in zip(X, numbers, strict=True):
        label(
            draw,
            (x, 112),
            title,
            23,
            white if tag == "pilotB" else gold if tag == "pilotA" else teal,
            bold=True,
        )
        for name, caption, center, top in [
            ("metal", "镜筒细棱", (919, 272), 146),
            ("eye", "目镜轮廓", (757, 381), 562),
        ]:
            x0, y0, x1, y1 = crop = box(center, 304, 177)
            sub = np.s_[y0:y1, x0:x1]
            view.paste(Image.fromarray(im).crop(crop).resize((608, 354), Image.Resampling.NEAREST), (x, top))
            text = f"{caption}     x {x0}     y {y0}"
            if tag != "truth":
                ref = luma(target[sub])
                delta = luma(im[sub]) - ref
                edge = np.hypot(*np.gradient(ref)) > 12
                mae = float(np.mean(abs(delta), dtype="f8"))
                hard = float(np.mean(abs(delta[edge]), dtype="f8"))
                out.append(
                    dict(
                        arm=tag,
                        feature=name,
                        x=x0,
                        y=y0,
                        w=304,
                        h=177,
                        edge_pixels=int(edge.sum()),
                        mae=mae,
                        edge_mae=hard,
                        gradient=float(np.hypot(*np.gradient(delta))[edge].mean()),
                    )
                )
                text = f"亮度 MAE   {mae:.3f}      强边缘 MAE   {hard:.3f}"
            label(draw, (x, top + 381), text, 20, white)
    label(draw, (24, 993), scenes["attic"][3], 17, muted)
    label(
        draw,
        (1896, 993),
        "局部最近邻放大    /    预试 A 与 B 单独对比，整片验收另用 64 spp",
        18,
        muted,
        right=True,
    )
    file = p / "attic-pilot-F201-200.png"
    if verify:
        assert np.array_equal(np.asarray(Image.open(file)), np.asarray(view))
    else:
        view.save(file)
    g.store("attic-pilot-F201.csv", out, verify)


if __name__ == "__main__":
    run("--verify" in sys.argv)
