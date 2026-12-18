"""Verify exported files, evaluate motion and isolate Classroom's squared-error budget."""

import csv
import json
import subprocess as sp

import numpy as np
from PIL import Image, ImageDraw
from deliver import sha, failed_frames
from measure import out, movie, csvout, film, reference, frameset
from compare import BG, TEAL, WHITE, GREY, GOLD, label


def rows(name):
    with (out / name).open() as f:
        return list(csv.DictReader(f))


def files():
    info = []
    for f in sorted(out.rglob("*.mp4")):
        probe = json.loads(
            sp.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-show_entries",
                    "stream=width,height,nb_frames,duration,avg_frame_rate,pix_fmt",
                    "-of",
                    "json",
                    f,
                ]
            )
        )["streams"][0]
        assert [int(probe[k]) for k in ("width", "height", "nb_frames")] == [1920, 1080, 240], f
        assert float(probe["duration"]) == 10.0 and probe["avg_frame_rate"] == "24/1"
        sp.run(["ffmpeg", "-v", "error", "-xerror", "-threads", "2", "-i", f, "-f", "null", "-"], check=True)
        if f.parent.name == "sources":
            sc = f.name.split("-")[0]
            assert not failed_frames(f, sc), f
        info.append(dict(path=str(f.relative_to(out)), **probe, bytes=f.stat().st_size, sha256=sha(f)))
    csvout(out / "media.csv", info)


def regions(keys):
    # Fixed, mutually exclusive regions used for every method.
    y, x = np.indices((1080, 1920))
    labelmap = np.select([y >= 640, (x >= 448) & (x < 688) & (y >= 320), x >= 1488], [1, 2, 3], default=0)
    regions = ["upper_other", "front_rows", "blinds", "right_windows"]
    area = np.bincount(labelmap.ravel()) / labelmap.size
    ids = sorted(i + d for i in frameset("classroom") for d in (0, 1))
    table = []
    for k in keys:
        batches = []
        for i, img in zip(ids, film(movie("classroom", k), ids), strict=True):
            d = img.astype("f") - reference("classroom", i)
            sums = np.bincount(labelmap.ravel(), (d**2).sum(axis=2).ravel()) / d.size
            batches.append(sums)
        cur = np.mean(batches, axis=0)
        if k == "base":
            base = cur
        for i, v in enumerate(cur):
            table.append(
                dict(
                    method=k,
                    region=regions[i],
                    fraction=area[i],
                    local_mse=v / area[i],
                    weighted_mse=v,
                    increase=v - base[i],
                )
            )
    csvout(out / "classroom-regions.csv", table)


def timelines(hq):
    specs = [
        ("classroom", "教室", ["classroom-fast", "classroom-detail"] if hq else ["old", "classroom-fast"]),
        ("monster", "床下怪物", ["old", "monster-film"]),
        ("duo", "双漆球", ["duo-final", "duo-check"]),
    ]
    labels = {
        "classroom-fast": "快速版",
        "classroom-detail": "高预算版",
        "old": "上轮",
        "monster-film": "修后",
        "duo-final": "40 帧分段候选",
        "duo-check": "交付版",
    }
    page = Image.new("RGB", (1680, 1090), BG)
    d = ImageDraw.Draw(page)
    label(d, (40, 41), "NEOBLENDER", 24, WHITE, bold=True, mono=True)
    label(d, (252, 40), "逐帧稳定性    /    相对原版 64 spp 的亮度残差变化", 27, bold=True)
    label(d, (1632, 41), "239 组相邻帧    ·    越低越好", 19, GREY, right=True)
    summary = []
    for row, (s, heading, keys) in enumerate(specs):
        data = rows(s + "-sequence.csv")
        y = 115 + row * 312
        x0, x1 = 112, 1628
        label(d, (40, y - 12), heading, 24, bold=True)
        ceiling = 2.5 if s == "classroom" else 1.6
        for j in range(5):
            line = y + 40 + 45 * j
            d.line((x0, line, x1, line), fill="#344453", width=1)
            label(d, (x0 - 18, line), f"{ceiling * (4 - j) / 4:.2f}", 15, GREY, mono=True, right=True)

        def xpos(i):
            return x0 + round((x1 - x0) * (i - 1) / 238)

        for frame in (1, 40, 80, 120, 160, 200, 239):
            xx = xpos(frame)
            d.line((xx, y + 40, xx, y + 220), fill="#344453", width=1)
            label(d, (xx - 20, y + 244), f"F{frame:03}", 15, GREY, mono=True)
        for j, key in enumerate(keys):
            a = [r for r in data if r["method"] == key]
            if not a and key == "duo-final":
                continue
            ts = np.array([float(t["delta_gap"]) for t in a[1:]])
            assert len(a) == 240 and len(ts) == 239
            peak = int(ts.argmax() + 1)
            color = [GOLD, TEAL][j]
            xx = 260 + 710 * j
            d.line((xx, y - 11, xx + 46, y - 11), fill=color, width=4)
            label(
                d,
                (xx + 60, y - 13),
                f"{labels[key]}    均值 {ts.mean():.3f}    最高 {ts.max():.3f}   F{peak:03}",
                20,
                color,
                bold=True,
            )
            d.line(
                [(xpos(i + 1), y + 220 - round(v / ceiling * 180)) for i, v in enumerate(ts)], color, width=3
            )
            summary.append(
                dict(
                    scene=s,
                    method=key,
                    gap=np.mean([float(t["gap"]) for t in a]),
                    delta=ts.mean(),
                    p95=np.percentile(ts, 95),
                    max=ts.max(),
                    frame=peak,
                )
            )
    label(
        d,
        (40, 1054),
        "每个点为相邻两帧误差之差的平均绝对值，单位为 8 位亮度级。这里比较两条影片的时间变化，独立参考帧的误差另算。",
        19,
        GREY,
    )
    page.save(out / "motion.png")
    csvout(out / "motion.csv", summary)


if __name__ == "__main__":
    hq = movie("classroom", "classroom-detail").exists() and (out / "sources/classroom-detail.mp4").exists()
    regions(["base", "old", "classroom-fast"] + (["classroom-detail"] if hq else []))
    timelines(hq)
    files()
