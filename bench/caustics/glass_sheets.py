"""Use exactly the frames listed in the measurement manifest, without regrading."""

import csv
import json
import sys

import numpy as np
from glass_score import base, folder, regions
from PIL import Image
from run import out, size
from sheets import area, gold, ink, label, muted, openpng, sheet, teal, text


def read(path):
    with (path / "scores.csv").open() as f:
        return list(csv.DictReader(f))


def get(rows, k):
    if "@" in k:
        tag, n = k.rsplit("@", 1)
    else:
        tag, n = k, None
    matches = [v for v in rows if v["tag"] == tag and (n is None or n == v["spp"])]
    if len(matches) != 1:
        raise ValueError((tag, n, len(matches)))
    return matches[0]


def match(name, w, trials):
    p = base / str(w) / name
    src = folder(name, w)
    info = p / "cycles/full.json"
    cold = json.loads(info.read_text())["ms"] if info.is_file() else None
    caption = "8 × 1024 线性平均，无连续计时"
    if cold:
        caption = f"整帧 {cold / 1000:.3f} s"
    elif json.loads((p / "cycles/combine.json").read_text()).get("stage") == "stitch":
        caption = "8 个画面分区，各 8192，无连续计时"
    ref = src / "ref.png" if (src / "ref.png").is_file() else src / "full.png"
    frames = [
        (
            ink,
            "Cycles   /   8192",
            caption,
            openpng(ref),
            {},
        )
    ]
    rows = read(p)
    for title, tag in trials:
        r = get(rows, tag)
        wall = float(r["first"])
        caption = f"{wall / 1000:.3f} s    ·    {float(r['psnr']):.2f} dB"
        frames.append(
            (
                muted if title.startswith("原路径") else gold,
                title + "   /   " + r["spp"],
                caption,
                openpng(out / r["png"]),
                r,
            )
        )
    _color, title, caption, img, r = frames[-1]
    frames[-1] = teal, title, caption, img, r
    return frames


def compose(name, w, stamp, frames, full=True):
    p = base / str(w) / name
    h = w * 9 // 16
    n = len(frames)
    if full:
        board, dr = sheet(24 + (w + 12) * n, 144 + h)
        text(
            dr,
            (18, 8),
            label[name]
            + f"     {w} × {h}     /     原像素      ·      采样数为上限，时间取进程内首张，含建图与降噪",
            21,
            bold=True,
        )
        for j, (color, title, caption, img, _) in enumerate(frames):
            x = 18 + (w + 12) * j
            text(dr, (x, 52), title, 22, color, True)
            text(dr, (x, 91), caption, 18, muted)
            board.paste(img, (x, 126))
        board.save(p / (stamp + "-full.png"))
    crops = regions(name, w)
    scale = 2 if w == 640 else 1
    step = max(412, max(r[2] - r[0] for r in crops) * scale + 16)
    heights = [(r[3] - r[1]) * scale for r in crops]
    H = 260 + sum(heights) + heights[0]
    board, dr = sheet(32 + n * step, H)
    text(
        dr,
        (24, 12),
        label[name] + f"     {w} × {h}     /     局部 {scale}×      ·      首张时间与整图 PSNR",
        23,
        bold=True,
    )
    for j, (color, title, caption, img, r) in enumerate(frames):
        x = 24 + step * j
        text(dr, (x, 60), title, 20, color, True)
        text(dr, (x, 94), caption, 18, muted)
        y = 127
        for k, key in enumerate(("subject", "receiver", "subject")):
            box = crops[k % 2]
            region = img.crop(box)
            heading = area[name][k % 2]
            if k == 2:
                heading += "   /   绝对差 ×8"
                delta = np.abs(np.asarray(region, dtype=int) - np.asarray(frames[0][3].crop(box), dtype=int))
                region = Image.fromarray(np.minimum(255, delta * 8).astype(np.uint8))
            elif r:
                heading += f"     {float(r[key]):.2f} dB"
            text(dr, (x, y), heading, 16, muted)
            dims = (region.width * scale, region.height * scale)
            board.paste(region.resize(dims, Image.Resampling.NEAREST), (x, y + 29))
            y += dims[1] + 40
    board.save(p / (stamp + ".png"))


def render(name, w, stamp, trials, full=True):
    compose(name, w, stamp, match(name, w, trials), full)
    print(name, w, stamp, flush=True)


def products(name):
    w = size(name)[0]
    ctrl = ("原路径", "original-fdc-512-6-42-2")
    specs = [
        (
            "lobes",
            [
                ctrl,
                ("通用波瓣", "studio-st1-128_512-8-42-2@512"),
                ("合并波瓣", "studio-st3-512_1536-6-42-2@512"),
            ],
        ),
        (
            "sampling",
            [ctrl, ("合并波瓣", "studio-st3-512_1536-6-42-2@1536"), ("条件分层", "studio.t-st3-2304-4-42-2")],
        ),
        ("raw", [ctrl, ("降噪前", "studio.t.u-st4-3072-27-42-1"), ("OIDN", "studio.t-st4-3072-27-42-1")]),
        (
            "guide",
            [
                ctrl,
                ("关闭光子引导", "studio.t-st5-1536-10-42-2"),
                ("开启光子引导", "studio.t.g-st5-1536-10-42-2"),
            ],
        ),
    ]
    for stamp, trials in specs:
        render(name, w, stamp, trials, False)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        products(name)
    if not sys.argv[1:]:
        for row in json.loads((base / "selection.json").read_text()):
            render(**row)
