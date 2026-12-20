"""Image-only diagnostics. t08 was disqualified when a later Cycles child collided.

Keep it outside the accepted timing CSV. No clock data and no reference generation.
"""

import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import uniform_filter
from ten_analyze import REVIEW, R, reference
from ten_pair import home, read, sha

PUBLIC = home / "caustics/glass/r10"
RECORDS = Path(__file__).resolve().parent / "r10-results"
FAMILY = "/System/Library/Fonts/STHeiti Medium.ttc"


def dark(path):
    pic = Image.open(path).convert("RGB").crop(REVIEW["dark"])
    luminance = np.array(pic) @ np.array([0.2126, 0.7152, 0.0722])
    high = np.abs(luminance - uniform_filter(luminance, 3))
    return pic, float(luminance.mean()), float(high.mean())


def contact(samples):
    bg = "#12161c"
    white = "#f4f4fc"
    muted = "#c2cbd8"
    ref_color = "#cbeec6"
    frame = Image.new("RGB", (1256, 882), bg)
    d = ImageDraw.Draw(frame)

    def label(x, y, s, size=20, color=white):
        d.text((x, y), s, font=ImageFont.truetype(FAMILY, size), fill=color)

    label(30, 20, "香水瓶内暗部    /    相同位置，独立种子", 32)
    label(
        31,
        75,
        "原图 1280 × 720     ·     (619, 393) – (678, 462)     ·     400% 最近邻     ·     仅作画质诊断",
        20,
        muted,
    )

    def tile(x, y, key, color, title):
        image, level, fine = samples[key]
        label(x, y, title, 22, color)
        frame.paste(image.resize((236, 276), Image.Resampling.NEAREST), (x, y + 38))
        label(x, y + 323, f"亮度 {level:.2f}     高频 {fine:.2f}", 18, muted)

    tile(30, 298, "ref", ref_color, "Cycles    8192 spp")
    for i, seed in enumerate(("365", "2027", "7919")):
        for b, y, color, legend in (
            ("b14", 130, "#b6d9ff", "集成原版"),
            ("g14c", 490, "#ffcf85", "自动计权与停采"),
        ):
            tile(328 + i * 318, y, (seed, b), color, f"{legend}    {seed}")
    label(
        30,
        850,
        "亮度为区域平均值。高频为像素与 3 × 3 邻域均值的平均绝对差。两项都以 8 位色阶表示。",
        17,
        muted,
    )
    return frame


def main():
    ticket = R / "t08"
    evidence = read(RECORDS / "evidence.json")["t08"]
    assert evidence["excluded"] and len(evidence["ticket"]["completed"]) == 4
    samples = {"ref": dark(reference("perfume_glass")[1])}
    rows = []
    with (ticket / "metrics.csv").open() as f:
        for row in csv.DictReader(f):
            folder = ticket / row["tag"] / row["build"]
            req = evidence["jobs"][row["tag"] + "/" + row["build"]]
            assert req["result"]["raw"] == row["raw"] and req["result"]["png"] == row["png"]
            (image,) = folder.glob("*.png")
            assert sha(image) == row["png"]
            for k in ("ms", "trace", "first", "denoise"):
                row.pop(k, None)
            row["use"] = "image diagnostic only"
            if row["scene"] == "perfume_glass":
                sample = dark(image)
                samples[(row["seed"], row["build"])] = sample
                row.update(
                    dark_mean=sample[1],
                    dark_high=sample[2],
                    ref_mean=samples["ref"][1],
                    ref_high=samples["ref"][2],
                )
            rows.append(row)
    assert len(rows) == 8
    with (RECORDS / "t08-quality.csv").open("w") as fp:
        dump = csv.DictWriter(
            fp, fieldnames=list(dict.fromkeys(k for row in rows for k in row)), lineterminator="\n"
        )
        dump.writeheader()
        dump.writerows(rows)
    contact(samples).save(PUBLIC / "t08-perfume-dark.png")
    (PUBLIC / "t08-quality.csv").write_bytes((RECORDS / "t08-quality.csv").read_bytes())


if __name__ == "__main__":
    main()
