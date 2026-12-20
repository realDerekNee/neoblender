"""Compose benchmark contact sheets from the exact timed display buffers."""

import sys

from PIL import Image, ImageDraw, ImageFont
from ten_analyze import R, files, reference
from ten_pair import BASE, home, read

out = home / "caustics/glass/r10"
font = "/System/Library/Fonts/STHeiti Medium.ttc"
small = ImageFont.truetype(font, 19)
head = ImageFont.truetype(font, 28)


def panel(ticket, folder):
    t = R / ticket
    case = read(t / "ticket.json")
    cand = case["build"]
    slots = [t / folder / b for b in [BASE, cand]]
    rec = [read(f / "result.json") for f in slots]
    name = rec[0]["name"]
    seed = rec[0]["seed"]
    version = f"{ticket}-{name}-{seed}"
    if not rec[0].get("png"):
        return
    pngs = [files(f, a)[1] for f, a in zip(slots, rec)]
    if name == "perfume_glass":
        crop = (490, 224, 790, 720)
        title = "香水"
    elif name == "water":
        crop = (150, 8, 490, 360)
        title = "水杯"
    else:
        return
    display = reference(name)[1]
    if display is None:
        return
    pics = [Image.open(p).convert("RGB").crop(crop) for p in [display, *pngs]]
    w, h = (2 * v for v in pics[0].size)
    frame = Image.new("RGB", (3 * w + 64, h + 152), (24, 27, 32))
    pen = ImageDraw.Draw(frame)
    pen.text(
        (19, 17),
        f"{title}    /    {rec[0]['w']} × {rec[0]['h']}    /    种子 {seed}    /    200%",
        font=head,
        fill="#ffffff",
    )
    for i, (image, label) in enumerate(
        zip(pics, ["Cycles 8192 spp", f"集成原版     {rec[0]['spp']} spp 上限", f"自动计权与停采     {cand}"])
    ):
        x = 16 + i * (w + 16)
        pen.text((x, 66), label, font=small, fill=("#c2cbd8", "#b6d9ff", "#ffcf85")[i])
        frame.paste(image.resize((w, h), Image.Resampling.NEAREST), (x, 96))
    pen.text(
        (16, h + 111),
        f"R10    /    左侧仅作画质参考    /    裁切范围 ({crop[0]}, {crop[1]}) – ({crop[2]}, {crop[3]})    /    逐像素放大",
        font=small,
        fill="#c2cbd8",
    )
    frame.save(out / f"{version}.png")


if __name__ == "__main__":
    for ticket in sys.argv[1:]:
        for req in read(R / ticket / "ticket.json")["completed"]:
            if req.startswith(("perfume_glass:", "water:")):
                panel(ticket, req.replace(":", "-"))
