"""Single-arm diagnostic. It never substitutes for the R8 64 spp control."""

from hashlib import sha256
import sys
import numpy as np
from PIL import Image, ImageDraw
from offline15 import g, q, docs, references, unpack, delivery
import review15 as view


def sheet(k, verify):
    values = q.table(docs / f"{k}-observed.csv")
    assert [int(x["frame"]) for x in values] == g.ids
    delivery(k, k)
    low = min(values, key=lambda x: float(x["psnr"]))
    i = int(low["frame"])
    ref = references(k, True)[i]
    img = unpack(docs / f"{k}.mp4", i)
    assert sha256(img.tobytes()).hexdigest() == low["decoded_sha"]
    crop = view.box(view.maximum(((img.astype("f") - ref) ** 2).sum(axis=2)), 464, 161)
    _, title, _, credit = view.scenes[k]
    out = Image.new("RGB", (1920, 1080), view.ink)
    d = ImageDraw.Draw(out)
    view.label(d, (24, 38), f"R15    /    {title}     F{i:03}", 29, view.teal, bold=True)
    view.label(d, (580, 38), "Q 在 20 张参考帧中 PSNR 最低的一帧", 26, view.white, bold=True)
    view.label(
        d,
        (1896, 38),
        f"{float(low['psnr']):.3f} dB    /    SSIM {float(low['ssim']):.5f}",
        23,
        view.muted,
        mono=True,
        right=True,
    )
    d.line((24, 70, 1896, 70), "#344955", 3)
    for x, data, name in [(24, ref, "独立参考    /    256 spp"), (968, img, "Q    /    成片解码")]:
        im = Image.fromarray(data)
        view.label(d, (x, 103), name, 25, view.white, bold=True)
        out.paste(im.resize((928, 522), Image.Resampling.LANCZOS), (x, 133))
        view.mark(d, (x, 133), crop, 928 / 1920)
        view.label(d, (x, 683), "局部放大    /    200%", 21, view.white, bold=True)
        view.label(
            d, (x + 928, 683), f"x {crop[0]:04}    y {crop[1]:04}", 18, view.muted, right=True, mono=True
        )
        out.paste(im.crop(crop).resize((928, 322), Image.Resampling.NEAREST), (x, 710))
    view.label(d, (24, 1053), credit, 17, view.muted)
    view.label(
        d, (1896, 1053), "仅比较 Q 与独立参考，不能据此判定是否达到 64 spp 画质", 18, view.gold, right=True
    )
    file = docs / f"{k}-reference-F{i:03}-200.png"
    if not verify:
        out.save(file)
    saved = np.asarray(Image.open(file).convert("RGB"))
    x0, y0, x1, y1 = crop
    for x, data in ((24, ref), (968, img)):
        patch = data[y0:y1, x0:x1]
        assert np.array_equal(saved[710:1032, x : x + 928], np.repeat(np.repeat(patch, 2, axis=0), 2, axis=1))
    print(file.name, crop, q.sha(file))


if __name__ == "__main__":
    sheet(sys.argv[1], "--verify" in sys.argv)
