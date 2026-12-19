"""Post-hoc localization of errors using already-recorded survey rectangles. No changes to the gate."""

import sys
import numpy as np
from PIL import Image, ImageDraw
from grade9 import p, frames, store, read, references, ids
from compare import label, WHITE, BG, GOLD, TEAL, GREY


def inspect(key, verify):
    data = read(key + "-video.json")
    crops = {entry["frame"]: entry["regions"] for job in data["attempts"] for entry in job["surveys"]}
    ref = references(key, True)
    rows = []
    worst = None
    for i, images in enumerate(zip(frames(p / (key + "-64.mp4")), frames(p / (key + ".mp4")), strict=True)):
        if i not in ids:
            continue
        mask = np.zeros((1080, 1920), bool)
        for x, y, w, h, _ in crops[i]:
            mask[y : y + h, x : x + w] = True
        old, new = [np.square(f.astype("f") - ref[i]).mean(2) for f in images]
        extra = new - old
        row = dict(
            frame=i,
            fraction=mask.mean(),
            base=old.mean(dtype="f8"),
            test=new.mean(dtype="f8"),
            inside=(extra * mask).mean(dtype="f8"),
            outside=(extra * ~mask).mean(dtype="f8"),
        )
        rows.append(row)
        if worst is None or row["test"] - row["base"] > worst[0]:
            worst = (row["test"] - row["base"], i, images, new)
    store(key + "-regions.csv", rows, verify)
    assert len(rows) == 20
    print(
        key,
        "mean delta",
        np.mean([x["inside"] for x in rows]),
        np.mean([x["outside"] for x in rows]),
        "peak",
        worst[:2],
    )
    if verify:
        return
    _, i, (a, b), err = worst
    hot = np.clip(np.sqrt(err) / 24, 0, 1)
    colours = np.stack([np.minimum(1, hot * 2), np.minimum(hot, 1) * 0.85, hot**3 * 0.5], axis=-1)
    heat = Image.fromarray(np.uint8(colours * 255))
    hd = ImageDraw.Draw(heat)
    for x, y, w, h, _ in crops[i]:
        hd.rectangle((x, y, x + w - 1, y + h - 1), outline=TEAL, width=3)
    sheet = Image.new("RGB", (1920, 1256), BG)
    d = ImageDraw.Draw(sheet)
    label(
        d,
        (24, 40),
        f"NEOBLENDER    /    09      {key.upper()}     F{i:03}",
        28,
        WHITE,
        mono=True,
        bold=True,
    )
    label(d, (1896, 39), "20 帧中全图均方误差增幅最大的一帧", 22, GREY, right=True)
    for n, (image, title) in enumerate(
        zip(
            [Image.fromarray(a), Image.fromarray(b), Image.fromarray(ref[i]), heat],
            [
                "原版 64 spp",
                "自动选档",
                "独立参考 256 spp",
                "新片 RGB 均方根误差    ·    青框为补样区    ·    24 灰阶饱和",
            ],
            strict=True,
        )
    ):
        x = 24 + 944 * (n % 2)
        y = 113 + (n // 2) * 573
        label(d, (x, y - 15), title, 21, [GOLD, TEAL, WHITE, WHITE][n])
        sheet.paste(image.resize((928, 522), Image.Resampling.LANCZOS), (x, y + 14))
    sheet.save(p / (key + "-errors.png"))


if __name__ == "__main__":
    for key in sys.argv[1:]:
        if key != "--verify":
            inspect(key, "--verify" in sys.argv)
