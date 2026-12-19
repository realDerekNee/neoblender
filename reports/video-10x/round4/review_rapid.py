"""Separate normal-speed delivery check and four-times slow incident review."""

import json
from PIL import Image, ImageDraw

from review import (
    here,
    video,
    annotate,
    film,
    rows,
    finish,
    header,
    panel,
    label,
    movie,
    TEAL,
    GOLD,
    WHITE,
    crop,
)
from actors import footprints

out = here / "rapid"


def full():
    reg = {
        int(r["frame"]): json.loads(r["regions"])
        for r in rows("rapid/duo-surveys.csv")
        if r["file"] in json.loads((out / "duo-result.json").read_text())["segments"]
    }
    assert len(reg) == 240
    sources = [movie("duo", "base"), here / "sources/duo-auto.mp4", out / "duo-auto.mp4"]
    writer = video("rapid/comparison")
    for i, arr in enumerate(zip(*(film(s) for s in sources), strict=True)):
        page = annotate(
            "duo",
            i,
            [Image.fromarray(v) for v in arr],
            reg[i],
            None,
            captions=["原版 64 spp", "首次交付   /   整段恢复", "追加冷跑   /   单帧恢复"],
        )
        writer.stdin.write(page.tobytes())
        if i == 150:
            page.save(out / "comparison-F150.png")
    finish(writer)


def slow():
    info = json.loads((out / "incident.jsonl").read_text())
    first = int(info["input"].split("-")[1])
    files = [
        film(out / "rejected.mp4", range(60)),
        film(out / "repaired.mp4", range(60)),
        film(here / "sources/duo-auto.mp4", range(first, first + 60)),
    ]
    writer = video("rapid/incident-slow")
    for i, arr in enumerate(zip(*files, strict=True), start=first):
        page = panel("duo", i)
        d = ImageDraw.Draw(page)
        _, m = next(footprints(i))
        cx, cy, _ = m["body"]
        for j, a in enumerate(arr):
            x = 24 + 632 * j
            c = [GOLD, TEAL, WHITE][j]
            header(page, x, ["被拒收的片段", "只重算一帧，再编码原段", "首次交付，整段重算"][j], c)
            src = Image.fromarray(a)
            page.paste(src.resize((608, 342), Image.Resampling.LANCZOS), (x, 126))
            label(d, (x, 504), "接触处    /    放大 2 倍", 19, c)
            page.paste(
                crop(src, cx - 152, cy - 94, 304, 238).resize((608, 476), Image.Resampling.NEAREST),
                (x, 536),
            )
        mark = i == info["frame"]
        label(
            d,
            (1894, 1056),
            f"四分之一速度    ·    F{info['frame']:03} 真实闪变" + ("    ·    当前帧" if mark else ""),
            20,
            GOLD if mark else TEAL,
            right=True,
        )
        if mark:
            d.rectangle((23, 125, 633, 469), outline=GOLD, width=4)
        raw = page.tobytes()
        for _ in range(4):
            writer.stdin.write(raw)
    finish(writer)


if __name__ == "__main__":
    slow()
    full()
