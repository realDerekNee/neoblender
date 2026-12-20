"""Four-fold slow motion of Q, then 20 explicit spot checks against independent 256 spp images.

No inter-frame synthesis, no 64 spp source or relative-speed claim. The original 240-frame
movie and the reference frame receipts remain the evidence for the single-arm measurements.
"""

from hashlib import sha256
import json
import subprocess as sp
import sys

import numpy as np
from PIL import Image, ImageDraw
from offline15 import docs, g, q, references, delivery
from matched import read_frames
import review15 as v


def timeline(k):
    _, title, _, credit = v.scenes[k]
    measured, valid = delivery(k, k)
    assert valid and measured["sha"] == q.sha(docs / f"{k}.mp4")
    rows = {int(s["frame"]): s for s in q.table(docs / f"{k}-observed.csv")}
    truth = references(k, True)
    assert list(rows) == g.ids and set(rows) == set(truth)
    selected = {}
    for i, rgb in enumerate(read_frames(docs / f"{k}.mp4", 240)):
        if i in rows:
            assert sha256(rgb.tobytes()).hexdigest() == rows[i]["decoded_sha"]
            selected[i] = rgb
        canvas = Image.new("RGB", (1920, 1080), v.ink)
        pen = ImageDraw.Draw(canvas)
        v.label(pen, (28, 32), "R15    /    " + title, 25, v.teal, bold=True)
        v.label(pen, (460, 32), "Q 整片    /    四倍慢放", 23, v.white, bold=True)
        v.label(pen, (940, 32), "第 40 秒起对照 20 张独立参考", 21, v.muted)
        v.label(pen, (1892, 32), f"F{i:03} / 239", 22, v.white, mono=True, right=True)
        pen.line((96, 59, 96 + round(1728 * (i + 1) / 240), 59), v.teal, 3)
        picture = Image.fromarray(rgb).resize((1728, 972), Image.Resampling.LANCZOS)
        canvas.paste(picture, (96, 62))
        v.label(pen, (28, 1056), credit, 17, v.muted)
        v.label(pen, (1892, 1056), "仅展示新法连续运动，未插帧", 19, v.muted, right=True)
        yield i, canvas, [(96, 62, 1824, 1034)], 4

    # Keep both views and both frames of each reference pair at the same location.
    for idx, i in enumerate(g.ids):
        start = g.ids[idx // 2 * 2]
        if i == start:
            err = sum(((selected[j].astype("f") - truth[j]) ** 2).sum(axis=2) for j in (i, i + 1))
            crop = v.box(v.maximum(err), 464, 161)
        canvas = Image.new("RGB", (1920, 1080), v.ink)
        pen = ImageDraw.Draw(canvas)
        v.label(pen, (24, 38), f"R15    /    {title}     F{i:03}", 26, v.teal, bold=True)
        v.label(pen, (504, 38), f"选帧对照   {idx + 1:02} / 20     每帧停留一秒", 24, v.white, bold=True)
        d = rows[i]
        text = f"{float(d['psnr']):.3f} dB     SSIM {float(d['ssim']):.5f}"
        v.label(pen, (1896, 38), text, 22, v.white, mono=True, right=True)
        pen.line((24, 70, 1896, 70), "#344955", 3)
        targets = []
        for x, src, caption in (
            (24, truth[i], "独立参考    /    256 spp"),
            (968, selected[i], "Q    /    成片解码"),
        ):
            pic = Image.fromarray(src)
            v.label(pen, (x, 103), caption, 24, v.white, bold=True)
            canvas.paste(pic.resize((928, 522), Image.Resampling.LANCZOS), (x, 133))
            v.mark(pen, (x, 133), crop, 928 / 1920)
            v.label(pen, (x, 682), "局部放大    /    200%", 22, v.white, bold=True)
            v.label(pen, (x + 928, 682), f"x {crop[0]:04}   y {crop[1]:04}", 19, v.muted, mono=True, right=True)
            canvas.paste(pic.crop(crop).resize((928, 322), Image.Resampling.NEAREST), (x, 710))
            targets.extend([(x, 133, x + 928, 655), (x, 710, x + 928, 1032)])
        v.label(pen, (24, 1056), credit, 17, v.muted)
        v.label(pen, (1896, 1056), "仅供查看细节，不能判定是否达到 64 spp 画质", 19, v.gold, right=True)
        yield i, canvas, targets, 24


def render(k, path):
    cmd = [
        "ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-s", "1920x1080",
        "-pix_fmt", "rgb24", "-framerate", "6", "-i", "-", "-an", "-vf", "fps=24",
        "-c:v", "libx264", "-preset", "fast", "-threads", "3", "-crf", "14",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", path,
    ]
    with sp.Popen(cmd, stdin=sp.PIPE) as enc:
        for _, pic, _, repeats in timeline(k):
            data = pic.tobytes()
            for _ in range(repeats // 4):
                enc.stdin.write(data)
    assert enc.returncode == 0


def main(k, verify):
    path = docs / f"{k}-reference-slow.mp4"
    if not verify:
        render(k, path)
    metadata = json.loads(sp.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "frame=best_effort_timestamp_time:stream=width,height,r_frame_rate", "-of", "json", path
    ]))
    assert metadata["streams"] == [dict(width=1920, height=1080, r_frame_rate="24/1")]
    assert len(metadata["frames"]) == 1440 and all(
        abs(float(v["best_effort_timestamp_time"]) - i / 24) < 1e-5 for i, v in enumerate(metadata["frames"])
    )
    dest = read_frames(path, 1440)
    checks = []
    for i, pic, areas, repeats in timeline(k):
        def grab(frame, area):
            x, y, x1, y1 = area
            return v.luma(frame[y:y1:4, x:x1:4])
        expected = [grab(np.asarray(pic), box) for box in areas]
        for _ in range(repeats):
            frame = next(dest)
            err = [g.avg(abs(grab(frame, box) - ref)) for box, ref in zip(areas, expected, strict=True)]
            assert max(err) < 2
            checks.append(dict(display=len(checks), source=i, views=len(areas), max_luma_mae=max(err)))
    assert next(dest, None) is None and len(checks) == 1440
    g.store(f"{k}-reference-check.csv", checks, verify)
    print(k, "checked", len(checks), "max view MAE", max(x["max_luma_mae"] for x in checks), q.sha(path))


if __name__ == "__main__":
    main(sys.argv[1], "--verify" in sys.argv)
