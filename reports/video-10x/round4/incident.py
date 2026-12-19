"""Unaltered diagnostic crops of an actual post-encode incident."""

import json

import numpy as np
from PIL import Image, ImageDraw

from capture import here, tmp
from analyze import film, luma, mean, psnr, tiles, csvout
from compare import label, BG, WHITE, GREY, GOLD, TEAL


def compare():
    out = here / "rapid"
    incident = json.loads((out / "incident.jsonl").read_text())
    n = incident["frame"]
    path = tmp / "duo-film/movie.mp4"
    offset = int(incident["input"].split("-")[1])
    data = []
    for frame, (x, y, z) in enumerate(
        zip(
            film(out / "rejected.mp4", range(60)),
            film(out / "repaired.mp4", range(60)),
            film(path, range(offset, offset + 60)),
            strict=True,
        ),
        start=offset,
    ):
        row = dict(frame=frame)
        for key, candidate in [("bad", x), ("isolated", y)]:
            error = candidate.astype("f") - z
            row[key + "_mae"] = mean(abs(luma(error)))
            row[key + "_psnr"] = psnr(error)
        data.append(row)
        if frame == n:
            a = tiles(luma(x.astype("f") - z))
            v, u = np.unravel_index(a.argmax(), a.shape)
            left = int(np.clip(u * 40 + 20 - 152, 0, 1920 - 304))
            top = int(np.clip(v * 40 + 20 - 96, 0, 1080 - 192))
            stills = [x, y, z]
    csvout(out / "incident.csv", data)
    page = Image.new("RGB", (1920, 1030), BG)
    d = ImageDraw.Draw(page)
    label(d, (26, 42), f"双漆球    /    F{n:03}    ·    真实闪变与恢复", 32, WHITE, bold=True)
    label(d, (1893, 42), "同一帧、同一组视点    /    1920 × 1080", 21, TEAL, right=True)
    titles = ["被拒收的输出", "只重算这一帧，再编码原段", "正式交付，整段重算"]
    for k, (image, title, color) in enumerate(zip(stills, titles, [GOLD, TEAL, WHITE])):
        x = 24 + k * 632
        label(d, (x, 102), title, 23, color, bold=True)
        photo = Image.fromarray(image)
        overview = photo.resize((608, 342), Image.Resampling.LANCZOS)
        ImageDraw.Draw(overview).rectangle(
            (left * 608 / 1920, top * 342 / 1080, (left + 304) * 608 / 1920, (top + 192) * 342 / 1080),
            outline=color,
            width=2,
        )
        page.paste(overview, (x, 132))
        label(d, (x, 510), f"最大偏差附近    /    放大 2 倍    ·    ({left}, {top})", 19, color)
        page.paste(
            photo.crop((left, top, left + 304, top + 192)).resize((608, 384), Image.Resampling.NEAREST),
            (x, 540),
        )
    label(
        d,
        (24, 974),
        "以正式交付作一致性检查。中间一列会经历额外一次编码，数据单列，未覆盖正式成片。",
        21,
        GREY,
    )
    page.save(out / "incident.png")
    print("local box", left, top, "peak MAE", a.max(), data[n - offset])


if __name__ == "__main__":
    compare()
