"""Check the actual 2x pixels used in each review still and the full slow-motion timeline."""

import json
from statistics import mean
import subprocess as sp
import sys
import numpy as np
from PIL import Image, ImageDraw
from review14 import X, ink, muted, teal, gold, white, scenes, label, luma
from score14 import g, q, read, p, keys, references


def repeat(src):
    return np.repeat(np.repeat(src, 2, axis=0), 2, axis=1)


def decoded(stream):
    # Read all four timed copies, not just the first display frame of each source.
    with sp.Popen(
        [
            "ffmpeg",
            "-v",
            "error",
            "-xerror",
            "-threads",
            "3",
            "-i",
            stream,
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ],
        stdout=sp.PIPE,
    ) as proc:
        for _ in range(960):
            data = proc.stdout.read(1920 * 1080 * 3)
            assert len(data) == 1920 * 1080 * 3
            yield np.frombuffer(data, "u1").reshape(1080, 1920, 3)
        assert not proc.stdout.read(1)
    assert proc.returncode == 0


def validate(k, verify):
    entry = read(k + "-review")
    slow = p / entry["movie"]
    assert q.sha(slow) == entry["sha"] and q.sha(p / (k + "-64.mp4")) == entry["base"]
    assert q.sha(p / (k + ".mp4")) == entry["test"]
    metadata = json.loads(
        sp.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height,r_frame_rate,duration:frame=best_effort_timestamp_time",
                "-of",
                "json",
                slow,
            ]
        )
    )
    assert metadata["streams"][0] == dict(width=1920, height=1080, r_frame_rate="24/1", duration="40.000000")
    pts = metadata["frames"]
    assert len(pts) == 960 and all(
        abs(float(x["best_effort_timestamp_time"]) - i / 24) < 1e-5 for i, x in enumerate(pts)
    )
    review = decoded(slow)
    refs = references(k, True)
    x0, y0, x1, y1 = entry["crop"]
    timeline = []
    stills = []
    sample = None
    last = None
    for i, (a, b) in enumerate(zip(q.frames(p / (k + "-64.mp4")), q.frames(p / (k + ".mp4")), strict=True)):
        for s in entry["stills"]:
            if s["frame"] != i:
                continue
            image = p / s["file"]
            assert q.sha(image) == s["sha"]
            sheet = np.asarray(Image.open(image).convert("RGB"))
            left, top, right, bottom = s["crop"]
            region = np.s_[top:bottom, left:right]
            if s["reason"] == "motion":
                change = abs((luma(b) - luma(last[1])) - (luma(a) - luma(last[0])))
                first = np.repeat(np.uint8(np.clip(12 * change, 0, 255))[:, :, None], 3, axis=2)
            else:
                first = refs[i]
            row = dict(frame=i, reason=s["reason"], left=left, top=top, w=right - left, h=bottom - top)
            pixels = []
            for x, src, tag in zip(X, (first, a, b), ("first", "base", "new"), strict=True):
                patch = src[region]
                enlarged = repeat(patch)
                assert enlarged.shape == (354, 608, 3)
                assert np.array_equal(sheet[504:858, x : x + 608], enlarged)
                pixels.append(enlarged)
                if tag != "first":
                    row[tag + "_mae"] = (
                        g.avg(abs(luma(patch) - luma(first[region]))) if s["reason"] != "motion" else ""
                    )
            if s["reason"] == "space":
                sample = (pixels, row, s["score"])
            stills.append(row)
        expected = [luma(src[y0:y1, x0:x1]) for src in (a, b)]
        for offset in range(4):
            rendered = next(review)
            errors = []
            for x, target in zip((24, 968), expected, strict=True):
                y = luma(rendered[710:1032, x : x + 928])
                # H.264 is lossy. Compare each 2x2 footprint back in source pixel units.
                down = (y[0::2, 0::2] + y[1::2, 0::2] + y[0::2, 1::2] + y[1::2, 1::2]) * 0.25
                errors.append(g.avg(abs(down - target)))
            timeline.append(
                dict(output=4 * i + offset, source=i, base_crop_mae=errors[0], new_crop_mae=errors[1])
            )
        last = (a, b)
    assert next(review, None) is None and len(timeline) == 960 and len(stills) == len(entry["stills"])
    assert sample is not None
    g.store(k + "-slow-check.csv", timeline, verify)
    g.store(k + "-crop-check.csv", stills, verify)
    errors = [x[f] for x in timeline for f in ("base_crop_mae", "new_crop_mae")]
    print(
        k,
        "copies",
        len(errors),
        "mean luma MAE",
        mean(errors),
        "max",
        max(errors),
        "stills",
        len(stills),
        "summary",
        sample[1],
        flush=True,
    )
    return sample


def contact(items, verify):
    view = Image.new("RGB", (1920, 1456), ink)
    d = ImageDraw.Draw(view)
    label(d, (24, 40), "NEOBLENDER    /    R14", 25, teal, mono=True, bold=True)
    label(d, (490, 40), "各片 PSNR 相对原版降幅最大的参考帧", 28, white, bold=True)
    label(d, (1896, 40), "R6     200%", 25, teal, mono=True, bold=True, right=True)
    d.line((24, 75, 1896, 75), "#354853", 3)
    for x, title, color in zip(
        X,
        ("独立参考    /    256 spp", "原版    /    64 spp", "新版    /    自适应采样与视频降噪"),
        (teal, gold, white),
        strict=True,
    ):
        label(d, (x, 110), title, 24, color, bold=True)
    for j, (k, (images, rec, score)) in enumerate(zip(keys, items, strict=True)):
        top = 145 + 420 * j
        for x, img in zip(X, images, strict=True):
            view.paste(Image.fromarray(img), (x, top))
        label(d, (X[0], top + 380), f"{scenes[k][1]}    F{rec['frame']:03}     整帧  {score}", 20, teal)
        for x, tag in zip(X[1:], ("base", "new"), strict=True):
            label(d, (x, top + 380), f"局部亮度 MAE    {rec[tag + '_mae']:.3f}", 20, white)
    label(
        d,
        (24, 1427),
        "Attic  /  NVIDIA      ·      Sprite Fright  /  Blender Studio      ·      Lone Monk  /  Monorender       CC BY  改编",
        16,
        muted,
    )
    label(d, (1896, 1427), "同一帧的同一位置    /    每格取 304 × 177 像素", 17, muted, right=True)
    dest = p / "worst-200.png"
    if verify:
        assert np.array_equal(np.asarray(Image.open(dest)), np.asarray(view))
    else:
        view.save(dest)


if __name__ == "__main__":
    verify = "--verify" in sys.argv
    selected = [k for k in keys if k in sys.argv] or keys
    items = [validate(k, verify) for k in selected]
    if len(items) == 3:
        contact(items, verify)
