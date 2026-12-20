"""Full films above 1:1 details. Display uses a second encode, never an input to scoring."""

from contextlib import ExitStack
import subprocess as sp
import json
import sys
from PIL import Image, ImageDraw
from score13 import p, q, r, t
from reel13 import label, scenes, ink, white, muted, teal, gold, rose
from reel12 import encoder


def header(scene, route, row, slow):
    number, name, detail, credit = scenes[scene]
    ok = row["accepted"] == "True"
    color = teal if ok else rose
    src = f"{float(row['avg_spp']):g}"
    assert float(src) == int(route[1:])
    x, y = {"attic": (496, 200), "cone": (496, 565), "cloister": (496, 386)}[scene]
    sheet = Image.new("RGB", (1920, 1080), ink)
    d = ImageDraw.Draw(sheet)
    label(d, (24, 35), "NEOBLENDER    /    13     " + number, 23, teal, mono=True, bold=True)
    label(d, (465, 35), name, 27, white, bold=True)
    label(d, (857, 35), "通过成片验收" if ok else "未通过成片验收", 23, color, bold=True)
    d.line((24, 69, 1896, 69), "#334857", 3)
    for side, u in enumerate((24, 968)):
        title = "原版   /   逐帧 64 spp" if not side else "视频降噪   /   逐像素实测 " + src + " spp"
        caption = (
            f"{float(row['base']):.2f} s"
            if not side
            else f"{float(row['wall']):.2f} s    {float(row['speed']):.2f}x"
        )
        label(d, (u, 104), title, 24, color if side else gold, bold=True)
        label(d, (u + 928, 104), caption, 22, white, right=True, mono=True)
        label(d, (u, 692), "原尺寸局部    /    " + detail, 22, white, bold=True)
        label(d, (u + 928, 692), f"1:1    x {x:04}    y {y:04}", 18, muted, mono=True, right=True)
    label(d, (24, 1055), credit, 18, muted)
    tail = "四倍慢放    ·    重复原帧，无插帧" if slow else "亮度误差与时间残差均对独立 256 spp 参考验收"
    label(d, (1896, 1055), tail, 18, muted, right=True)
    return sheet, (x, y, x + 928, y + 308)


def part(tag):
    scene, route = tag.split("-")
    (row,) = q.table(p / f"{tag}-result.csv")
    worst = int(row["worst"])
    trial = next(x for x in q.table(p / "summary.csv") if x["clip"] == tag)
    drop = int(trial["lowest_delta_frame"])
    frames = sorted(
        {
            j
            for i in (16, 103, 229, worst, drop)
            for start in (min(222, max(0, i - 9)),)
            for j in range(start, start + 18)
        }
    )
    template, box = header(scene, route, row, False)
    slow, _ = header(scene, route, row, True)
    targets = [r / f"{tag}-{kind}.mp4" for kind in ("comparison", "slow")]
    with ExitStack() as ctx:
        a, b = [ctx.enter_context(encoder(x)) for x in targets]
        streams = q.frames(t / f"{scene}-64.mp4"), q.frames(p / f"{tag}.mp4")
        for i, images in enumerate(zip(*streams, strict=True)):
            tiles = [Image.fromarray(image) for image in images]
            body = [(im.resize((928, 522), Image.Resampling.LANCZOS), im.crop(box)) for im in tiles]
            for held in (False, True) if i in frames else (False,):
                canvas = (slow if held else template).copy()
                d = ImageDraw.Draw(canvas)
                stamp = ("0.25x   " if held else "24 fps   ") + f"F{i:03} / 239"
                label(d, (1896, 35), stamp, 22, white, mono=True, right=True)
                d.line((24, 69, 24 + round(1872 * i / 239), 69), teal, 3)
                for (top, bottom), u in zip(body, (24, 968)):
                    canvas.paste(top, (u, 138))
                    canvas.paste(bottom, (u, 720))
                if not held and i == 103:
                    canvas.save(p / f"{tag}-F103.png")
                buf = canvas.tobytes()
                if held:
                    for _ in range(4):
                        b.stdin.write(buf)
                else:
                    a.stdin.write(buf)
    assert i == 239 and not a.returncode and not b.returncode
    (r / f"{tag}-part.json").write_text(
        json.dumps(
            dict(
                clip=tag,
                slow=frames,
                crop=box,
                worst=worst,
                lowest_psnr_delta_frame=drop,
                src=q.sha(p / f"{tag}.mp4"),
                base=q.sha(t / f"{scene}-64.mp4"),
            )
        )
    )
    print(tag, len(frames), flush=True)


def join(route):
    records = []
    for scene in ["cone", "attic", "cloister"]:
        tag = f"{scene}-{route}"
        if not (p / f"{tag}-result.csv").exists():
            continue
        data = json.loads((r / f"{tag}-part.json").read_text())
        assert data["src"] == q.sha(p / f"{tag}.mp4") and data["base"] == q.sha(t / f"{scene}-64.mp4")
        records.append(data)
    assert records
    for kind in ["comparison", "slow"]:
        lines = "".join("file '" + a["clip"] + "-" + kind + ".mp4'\n" for a in records)
        manifest = r / f"{route}-{kind}.txt"
        manifest.write_text(lines)
        out = p / f"{route}-{kind}.mp4"
        sp.run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-f",
                "concat",
                "-safe",
                "1",
                "-i",
                manifest,
                "-c",
                "copy",
                "-movflags",
                "+faststart",
                out,
            ],
            check=True,
        )
        probe = json.loads(
            sp.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-count_frames",
                    "-select_streams",
                    "v:0",
                    "-show_entries",
                    "stream=width,height,nb_read_frames,r_frame_rate",
                    "-of",
                    "json",
                    out,
                ]
            )
        )["streams"][0]
        expect = sum(len(x["slow"]) * 4 if kind == "slow" else 240 for x in records)
        assert probe == dict(width=1920, height=1080, nb_read_frames=str(expect), r_frame_rate="24/1")
        print(out.name, expect)
    (p / f"{route}-review.json").write_text(json.dumps(records) + "\n")


if __name__ == "__main__":
    r.mkdir(parents=True, exist_ok=True)
    for item in sys.argv[1:]:
        if item in ["u16", "u8"]:
            join(item)
        else:
            part(item)
