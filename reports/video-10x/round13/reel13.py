"""Synchronized full-speed and four-times-held review of the final decoded streams."""

import sys
import csv
import json
import subprocess as sp
from contextlib import ExitStack
from PIL import Image, ImageDraw
from score13 import p, t, q

sys.path.insert(0, str(t))
from reel12 import label, scenes, ink, white, muted, teal, gold, rose  # noqa: E402

W, H = 1920, 1248
X, Y = 928, 522
coords = [(24, 106), (968, 106), (24, 678), (968, 678)]
titles = {
    "a": "A   /   局部减样",
    "b16": "B   /   降噪 16 档",
    "b8": "B   /   降噪 8 档",
    "stack": "A+B   /   五帧叠加",
    "64": "原版   /   逐帧    64 spp",
    "u16": "降噪    /    固定 16 spp",
    "u8": "降噪    /    固定 8 spp",
    "prior": "第 12 轮   /   合批    64 spp",
}


def encoder(path):
    return sp.Popen(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-s",
            f"{W}x{H}",
            "-pixel_format",
            "rgb24",
            "-framerate",
            "24",
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-threads",
            "4",
            "-preset",
            "fast",
            "-crf",
            "12",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            path,
        ],
        stdin=sp.PIPE,
    )


def result(key, label):
    path = p / (key + "-" + label + "-result.csv")
    if label == "prior":
        path = (p if key == "cloister" else t) / (key + "-result.csv")
    if label == "64":
        return {}
    with path.open() as f:
        (row,) = csv.DictReader(f)
    return row


def template(key, labels, rows, slow):
    _, title, detail, credit = scenes[key]
    panel = Image.new("RGB", (W, H), ink)
    draw = ImageDraw.Draw(panel)
    label(draw, (24, 30), "NEOBLENDER    /    13", 24, teal, mono=True, bold=True)
    label(draw, (422, 30), title + "    ·    " + detail, 24, white, bold=True)
    label(
        draw, (1494, 30), "原尺寸局部     0.25×" if slow else "全片同步     24 fps", 22, white, right=True
    )
    label(draw, (1896, 30), "F000 / 239", 21, muted, mono=True, right=True)
    draw.line((24, 57, 1895, 57), "#354952", 3)
    for name, row, (x, y) in zip(labels, rows, coords, strict=True):
        base = name == "64"
        col = gold if base else teal if row["accepted"] == "True" else rose
        caption = "基准" if base else ("通过" if row["accepted"] == "True" else "未通过")
        desc = titles[name]
        if name in ("a", "stack", "b16", "b8"):
            desc += f"     实测 {float(row['avg_spp']):.2f} spp"
        label(draw, (x, y - 24), desc, 23, white, bold=True)
        label(draw, (x + 490, y - 24), caption, 20, col, bold=True)
        timing = (
            f"{float(rows[1]['base']):.2f} s"
            if base
            else f"{float(row['wall']):.2f} s   {float(row['speed']):.2f}x"
        )
        label(draw, (x + X - 15, y - 24), timing, 20, muted, right=True, mono=True)
    label(draw, (24, 1223), credit, 17, muted)
    label(
        draw,
        (1896, 1223),
        "同一机位逐帧对齐   ·   四倍慢放无插帧"
        if slow
        else "倍数按原版用时除以各版交付用时   ·   粉色未过验收",
        18,
        muted,
        right=True,
    )
    return panel


def source(key, route):
    if route == "prior":
        return t / (key + ".mp4")
    return (t if route == "64" else p) / (key + "-" + route + ".mp4")


def render(key, labels, suffix=""):
    base = key + suffix
    rows = [result(key, x) for x in labels]
    # Frame selections include each worst adjacent change and all three gate samples.
    points = {16, 103, 229} | {int(x["worst"]) for x in rows[1:]}
    slowframes = sorted(
        set.union(*[set(range(max(0, min(i - 9, 222)), max(0, min(i - 9, 222)) + 18)) for i in points])
    )
    templates = [template(key, labels, rows, b) for b in [False, True]]
    images = [q.frames(source(key, x)) for x in labels]
    u, v = {"attic": (496, 112), "cloister": (496, 286), "cone": (496, 411)}[key]
    crop = (u, v, u + X, v + Y)
    with ExitStack() as ctx:
        films = [
            ctx.enter_context(encoder(p / (base + "-" + tag + ".mp4"))) for tag in ["comparison", "slow"]
        ]
        for i, sequence in enumerate(zip(*images, strict=True)):
            frames = [Image.fromarray(x) for x in sequence]
            for slow in [0, 1] if i in slowframes else [0]:
                canvas = templates[slow].copy()
                draw = ImageDraw.Draw(canvas)
                draw.rectangle((1640, 6, 1919, 50), fill=ink)
                label(draw, (1896, 30), f"F{i:03} / 239", 21, white, mono=True, right=True)
                draw.line((24, 57, 24 + round(1871 * i / 239), 57), teal, 3)
                for img, xy in zip(frames, coords, strict=True):
                    canvas.paste(
                        img.crop(crop) if slow else img.resize((X, Y), Image.Resampling.LANCZOS), xy
                    )
                if slow and i == 103:
                    canvas.save(p / (base + "-F103.png"))
                data = canvas.tobytes()
                for _ in range(4 if slow else 1):
                    films[slow].stdin.write(data)
    for film, tag, num in zip(films, ["comparison", "slow"], [240, len(slowframes) * 4], strict=True):
        assert not film.returncode
        path = p / (base + "-" + tag + ".mp4")
        probe = sp.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-count_frames",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=nb_read_frames,width,height,r_frame_rate",
                "-of",
                "json",
                path,
            ]
        )
        row = json.loads(probe)["streams"][0]
        assert (int(row["nb_read_frames"]), row["width"], row["height"], row["r_frame_rate"]) == (
            num,
            W,
            H,
            "24/1",
        )
    (p / (base + "-review.json")).write_text(
        json.dumps(
            dict(routes=labels, crop=crop, slow=slowframes, credit=scenes[key][3]), ensure_ascii=False
        )
        + "\n"
    )
    print(base, labels, len(slowframes), flush=True)


if __name__ == "__main__":
    for k in sys.argv[1:]:
        if k.endswith("-fixed"):
            render(k.split("-")[0], ["64", "stack", "u16", "u8"], "-fixed")
        elif k.endswith("-stack"):
            render(k.split("-")[0], ["64", "a", "b16", "stack"], "-stack")
        else:
            render(k, ["64", "a" if (p / (k + "-a-result.csv")).exists() else "prior", "b16", "b8"])
