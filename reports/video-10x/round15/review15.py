"""Full synchronization and nearest-neighbour crops. Analyze only final decoded outputs."""

from offline15 import g, q, docs as p, keys, read, references, boxes
import media14
from reel12 import label, scenes, ink, white, gold, muted, teal, rose
from PIL import Image, ImageDraw
import numpy as np
from scipy.ndimage import maximum_filter, minimum_filter
import json
from math import log10
import sys
import subprocess as sp

X = (24, 656, 1288)
resample = Image.Resampling
explain = {
    "space": "PSNR 相对基线最低",
    "time": "相邻帧时间残差比最高",
    "motion": "整片帧间变化分歧最大",
    "metal": "黄铜细棱与镜筒高光",
    "eye": "目镜与支架交界",
    "plinth": "柱基石阶与外轮廓",
}


def select(k):
    frames = {(int(t["frame"]), t["method"]): t for t in q.table(p / (k + "-frames.csv"))}

    def psnr(i):
        return float(frames[i, "new"]["psnr"]) - float(frames[i, "base"]["psnr"])

    def ratio(i):
        return float(frames[i, "new"]["tmae"]) / float(frames[i, "base"]["tmae"])

    timeline = q.table(p / (k + "-movement.csv"))
    s = min(g.ids, key=psnr)
    t = max((i for i in g.ids if i - 1 in g.ids), key=ratio)
    m = max(timeline, key=lambda x: float(x["delta"]))
    result = {
        "space": (s, f"{psnr(s):+.3f} dB"),
        "time": (t, f"{ratio(t):.3f}x"),
        "motion": (int(m["frame"]), f"{float(m['delta']):.4f} levels"),
    }
    if k == "attic":
        for tag in ("metal", "eye"):
            result[tag] = (201, f"{psnr(201):+.3f} dB")
    if k == "cloister":
        result["plinth"] = (60, f"{psnr(60):+.3f} dB")
    return result, frames


def box(center, w, h):
    x = max(0, min(1920 - w, int(center[0]) - w // 2))
    y = max(0, min(1080 - h, int(center[1]) - h // 2))
    return (x, y, x + w, y + h)


def maximum(err):
    sums = err.reshape(12, 90, 20, 96).sum(axis=(1, 3))
    y, x = np.unravel_index(sums.argmax(), sums.shape)
    return int(x) * 96 + 48, int(y) * 90 + 45


def mark(draw, pos, crop, scale):
    x, y = pos
    rect = tuple(round(x + (i * scale)) if n % 2 == 0 else round(y + (i * scale)) for n, i in enumerate(crop))
    draw.rectangle(rect, outline=teal, width=2)


def screenshot(k, reason, i, score, ref, base, new, err):
    # The diagnostic crops enter only the offline review.
    center = maximum(err)
    if reason in boxes.get((k, i), {}):
        x, y, _, _ = boxes[k, i][reason]
        center = (x + 152, y + 88)
    crop = box(center, 304, 177)
    special = reason == "motion"
    _, title, _, credit = scenes[k]
    sheet = Image.new("RGB", (1920, 900), ink)
    d = ImageDraw.Draw(sheet)
    label(d, (24, 40), f"NEOBLENDER     /     R15     F{i:03}", 24, teal, mono=True, bold=True)
    label(d, (548, 40), title + "      /      " + explain[reason], 27, white, bold=True)
    label(d, (1896, 40), score, 24, white, mono=True, right=True)
    d.line((24, 77, 1896, 77), "#344955", 3)
    left = (
        Image.fromarray(np.uint8(np.clip(12 * err, 0, 255))).convert("RGB")
        if special
        else Image.fromarray(ref)
    )
    columns = [left, Image.fromarray(base), Image.fromarray(new)]
    headers = [
        "帧间变化差异    /    亮度 × 12" if special else "独立参考    /    256 spp",
        "原版    /    逐帧 64 spp",
        "新版    /    自适应采样与视频降噪",
    ]
    for x, im, header, hue in zip(X, columns, headers, (teal, gold, white)):
        label(d, (x, 109), header, 23, hue, bold=True)
        pos = (x, 141)
        sheet.paste(im.resize((608, 342), resample.LANCZOS), pos)
        mark(d, pos, crop, 608 / 1920)
        sheet.paste(im.crop(crop).resize((608, 354), resample.NEAREST), (x, 504))
    label(d, (24, 880), credit, 16, muted)
    caption = "帧差图仅显示两版的分歧" if special else "下排取相同位置的原始像素"
    label(d, (935, 880), caption, 17, muted)
    label(
        d,
        (1896, 880),
        f"200%   x {crop[0]:04}   y {crop[1]:04}   304 x 177 px",
        17,
        teal,
        right=True,
        mono=True,
    )
    name = f"{k}-{reason}-F{i:03}-200.png"
    sheet.save(p / name)
    return dict(reason=reason, frame=i, score=score, crop=crop, center=center, file=name, sha=q.sha(p / name))


def luma(x):
    return g.assess6.luma(x.astype("f"))


def details(k):
    ref = references(k, True)
    targets, rows = select(k)
    info = []
    stats = []
    previous = None
    for i, (a, b) in enumerate(zip(q.frames(p / f"{k}-64.mp4"), q.frames(p / f"{k}.mp4"), strict=True)):
        if i in ref:
            t = ref[i].astype("f")
            y = luma(t)
            ea, eb = [np.square(x - t).sum(axis=2, dtype="f8") for x in (a, b)]
            for arm, energy in zip(("base", "new"), (ea, eb)):
                assert abs(10 * log10(3 * 255**2 / energy.mean()) - float(rows[i, arm]["psnr"])) < 0.0001
            span = maximum_filter(y, 3) - minimum_filter(y, 3)
            for kind, mask in [
                ("low", span <= 2),
                ("medium", (span > 2) & (span <= 12)),
                ("high", span > 12),
            ]:
                stats.append(
                    dict(
                        frame=i,
                        contrast=kind,
                        pixels=int(mask.sum()),
                        base_sse=int(ea[mask].sum()),
                        new_sse=int(eb[mask].sum()),
                    )
                )
        for reason, (at, value) in targets.items():
            if i != at:
                continue
            if reason == "motion":
                err = abs((luma(b) - luma(previous[1])) - (luma(a) - luma(previous[0])))
            elif reason == "time":
                dt = luma(ref[i]) - luma(ref[i - 1])
                err = abs(luma(b) - luma(previous[1]) - dt) - abs(luma(a) - luma(previous[0]) - dt)
            else:
                err = eb - ea
            info.append(screenshot(k, reason, i, value, ref.get(i), a, b, err))
        previous = (a, b)
    assert i == 239 and len(info) == len(targets) and len(stats) == 60
    g.save(p / f"{k}-contrast.csv", stats)
    return info


def slow(k, stills):
    (row,) = q.table(p / f"{k}-result.csv")
    num, title, description, credit = scenes[k]
    focus = {"attic": "metal", "cloister": "plinth"}.get(k, "space")
    if k == "cloister":
        description = "柱基轮廓与石阶"
    loc = next(s["center"] for s in stills if s["reason"] == focus)
    crop = box(loc, 464, 161)
    sheet = Image.new("RGB", (1920, 1080), ink)
    d = ImageDraw.Draw(sheet)
    (verdict,) = q.table(p / f"{k}-verdict.csv")
    passed = verdict["passed"] == "True"
    label(d, (24, 36), "NEOBLENDER   /   R15     " + num, 23, teal, bold=True, mono=True)
    label(d, (492, 36), title, 28, white, bold=True)
    label(d, (875, 36), "验收通过" if passed else "验收未通过", 23, teal if passed else rose, bold=True)
    label(d, (1240, 36), "四倍慢放    /    无插帧", 22, muted)
    d.line((24, 70, 1896, 70), "#334857", 3)
    for is_new, x in enumerate((24, 968)):
        head = (
            f"自适应采样    /    实测 {float(row['avg_spp']):.2f} spp"
            if is_new
            else "原版    /    逐帧 64 spp"
        )
        stamp = (
            f"{float(row['wall']):.2f} s     {float(row['speed']):.2f}x"
            if is_new
            else f"{float(row['base']):.2f} s"
        )
        label(d, (x, 102), head, 24, white if is_new else gold, bold=True)
        label(d, (x + 928, 102), stamp, 22, white, mono=True, right=True)
        label(d, (x, 682), "200%    /    " + description, 21, white, bold=True)
        label(d, (x + 928, 682), f"x {crop[0]:04}    y {crop[1]:04}", 18, muted, right=True, mono=True)
    label(d, (24, 1053), credit, 17, muted)
    label(d, (1896, 1053), "两侧取同一画幅与同一时刻，局部按最近邻放大", 18, muted, right=True)
    file = p / f"{k}-slow.mp4"
    # Slow by repeating the exact frames, without estimating intermediate colors.
    with sp.Popen(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-s",
            "1920x1080",
            "-pix_fmt",
            "rgb24",
            "-framerate",
            "6",
            "-i",
            "-",
            "-an",
            "-vf",
            "fps=24",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "14",
            "-threads",
            "4",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            file,
        ],
        stdin=sp.PIPE,
    ) as proc:
        for i, frames in enumerate(
            zip(q.frames(p / (k + "-64.mp4")), q.frames(p / (k + ".mp4")), strict=True)
        ):
            view = sheet.copy()
            draw = ImageDraw.Draw(view)
            label(draw, (1896, 36), f"F{i:03} / 239", 22, white, mono=True, right=True)
            draw.line((24, 70, 24 + round(1872 * i / 239), 70), teal, 3)
            for x, rgb in zip((24, 968), frames):
                src = Image.fromarray(rgb)
                view.paste(src.resize((928, 522), resample.LANCZOS), (x, 133))
                mark(draw, (x, 133), crop, 928 / 1920)
                view.paste(src.crop(crop).resize((928, 322), resample.NEAREST), (x, 710))
            proc.stdin.write(view.tobytes())
    assert i == 239 and not proc.returncode
    metadata = json.loads(
        sp.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-count_frames",
                "-show_entries",
                "stream=width,height,r_frame_rate,nb_read_frames,duration",
                "-of",
                "json",
                file,
            ]
        )
    )["streams"][0]
    assert (
        metadata["nb_read_frames"] == "960"
        and float(metadata["duration"]) == 40
        and metadata["r_frame_rate"] == "24/1"
        and (metadata["width"], metadata["height"]) == (1920, 1080)
    )
    return dict(
        sha=q.sha(file),
        movie=file.name,
        crop=crop,
        probe=metadata,
        stills=stills,
        base=read(k + "-64")["sha"],
        test=read(k)["sha"],
    )


if __name__ == "__main__":
    verify = "--verify" in sys.argv
    for k in [i for i in sys.argv if i in keys] or keys:
        if not verify:
            result = slow(k, details(k))
            (p / f"{k}-review.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
            print(k, result["movie"], [s["frame"] for s in result["stills"]], flush=True)
        else:
            assert {s["reason"]: s["frame"] for s in read(k + "-review")["stills"]} == {
                name: value[0] for name, value in select(k)[0].items()
            }
        for s in read(k + "-review")["stills"]:
            if s["reason"] in boxes.get((k, s["frame"]), {}):
                assert tuple(s["crop"]) == boxes[k, s["frame"]][s["reason"]]
        media14.validate(k, verify)
