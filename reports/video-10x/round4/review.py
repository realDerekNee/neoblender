"""Only use decoded outputs for review. Boxes are diagnostic overlays."""

import csv
import json
import shutil
import subprocess as sp
import sys
from PIL import Image, ImageDraw

from capture import tmp, here, frames, sha
from analyze import movie, attempts, take, reference
from measure import boxes, film, csvout
from compare import label, BG, GOLD, TEAL, WHITE, GREY
from review3 import credits, header

credit = dict(credits, blind="Race Spaceship   /   Alessandro Chiffi   /   ONdata Studio   /   CC BY")
names = dict(
    classroom="教室    /    三个指定机位定格",
    monster="床下怪物    /    轮廓与遮挡",
    duo="双漆球    /    运动与反射",
    blind="Race Spaceship    /    冻结规则盲测",
)
source = here / "sources"


def video(key):
    return sp.Popen(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "1920x1080",
            "-framerate",
            "24",
            "-i",
            "-",
            "-an",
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
            here / (key + ".mp4"),
        ],
        stdin=sp.PIPE,
    )


def finish(p):
    p.stdin.close()
    assert p.wait() == 0


def panel(scene, i):
    im = Image.new("RGB", (1920, 1080), BG)
    d = ImageDraw.Draw(im)
    label(d, (24, 38), "NEOBLENDER", 24, WHITE, mono=True, bold=True)
    label(d, (227, 36), names[scene], 26, WHITE, bold=True)
    label(d, (1896, 39), f"F{i:03}   /   1920 × 1080    ·    24 fps", 20, TEAL, mono=True, right=True)
    d.line((24, 70, 1896, 70), "#394553", 2)
    label(d, (24, 1056), credit[scene], 17, GREY)
    return im


def box_map(img, regions):
    out = img.copy()
    d = ImageDraw.Draw(out)
    for x, y, w, h, spp in regions:
        d.rectangle((x, y, x + w - 1, y + h - 1), outline=TEAL, width=4)
    return out


def crop(im, x, y, w, h):
    x = min(max(x, 0), 1920 - w)
    y = min(max(y, 0), 1080 - h)
    return im.crop((x, y, x + w, y + h))


def rows(name):
    with (here / name).open() as f:
        return list(csv.DictReader(f))


def classroom():
    data = attempts(tmp / "classroom-film")
    signals = rows("classroom-frames.csv")
    encoder = video("classroom-three")
    for i in frames:
        (row,) = [r for r in data if r["probe"] == "auto" and r["first"] == i and not r["errors"]]
        reg = row["surveys"][0]["regions"]
        result = take(tmp / "classroom-film" / row["file"], 0)
        Image.fromarray(result).save(source / f"classroom-F{i:03}.png")
        im = panel("classroom", i)
        d = ImageDraw.Draw(im)
        images = [take(movie("classroom", "base"), i), result, reference("classroom", i)]
        for j, arr in enumerate(images):
            x = 24 + j * 632
            color = [GOLD, TEAL, WHITE][j]
            text = ["原版 64 spp", "自动补样", "独立参考 256 spp"][j]
            if j < 2:
                (info,) = [
                    v for v in signals if v["method"] == ["base", "auto"][j] and int(v["frame"]) == i
                ]
                text += f"    /    {float(info['psnr']):.2f} dB"
            header(im, x, text, color)
            a = Image.fromarray(arr)
            whole = box_map(a, reg) if j == 1 else a
            im.paste(whole.resize((608, 342), Image.Resampling.LANCZOS), (x, 126))
            for title, y, cx, cy in [("右窗", 506, 1312, 138), ("前排", 788, 1270, 842)]:
                label(d, (x, y - 16), title + "    /    原尺寸", 19, color)
                im.paste(crop(a, cx, cy, 608, 226), (x, y + 7))
        label(
            d,
            (1890, 1056),
            f"绿色框为自动追踪窗口    ·    含边界 {row['patch_pixels'] / 20736:.2f}%    ·    仅三张定格",
            19,
            TEAL,
            right=True,
        )
        im.save(here / f"classroom-F{i:03}.png")
        raw = im.tobytes()
        for _ in range(80):
            encoder.stdin.write(raw)
    finish(encoder)


def annotate(scene, i, imgs, regions, spot, *, captions=None):
    page = panel(scene, i)
    d = ImageDraw.Draw(page)
    blind = scene == "blind"
    w, h = (928, 522) if blind else (608, 342)
    for j, src in enumerate(imgs):
        x = 24 + j * (944 if blind else 632)
        color = GOLD if j == 0 else TEAL if j == len(imgs) - 1 else GREY
        text = "原版 64 spp" if j == 0 else "统一自动规则" if j == len(imgs) - 1 else "上轮手调"
        header(page, x, captions[j] if captions else text, color)
        page.paste(src.resize((w, h), Image.Resampling.LANCZOS), (x, 126))
        if scene == "monster":
            for key, desc, top in [("eye", "眼睛", 502), ("hand", "手指", 776)]:
                left, top_y, bw, bh = boxes(i)[key]
                label(d, (x, top - 16), desc + "    /    放大 2 倍", 18, color)
                patch = crop(src, left + bw // 2 - 134, top_y + bh // 2 - 58, 304, 118)
                page.paste(patch.resize((608, 236), Image.Resampling.NEAREST), (x, top + 4))
        elif scene == "duo":
            label(d, (x, 491), "窗外反射    /    原尺寸", 19, color)
            page.paste(crop(src, 664, 312, 608, 204), (x, 510))
            label(d, (x, 740), "球体与接触点    /    原尺寸", 19, color)
            from actors import footprints

            name, m = next(footprints(i))
            cx, cy, _ = m["body"]
            page.paste(crop(src, cx - 304, cy - 118, 608, 260), (x, 759))
        else:
            label(
                d,
                (x, 675),
                f"局部原尺寸    /    最大超额误差块所在区域    ·    固定观察窗   ({spot[0]}, {spot[1]})",
                19,
                color,
            )
            page.paste(crop(src, *spot, 928, 308), (x, 698))
    total = sum(w * h for x, y, w, h, _ in regions) / 20736.0
    label(d, (1893, 1056), f"补样 {len(regions)} 个区域    ·    累计 {total:.2f}%", 18, TEAL, right=True)
    return page


def full(scene):
    reg = {
        int(r["frame"]): json.loads(r["regions"])
        for r in rows(f"{scene}-surveys.csv")
        if r["file"] in json.loads((here / f"{scene}-result.json").read_text())["segments"]
    }
    assert len(reg) == 240
    worst = max(
        (r for r in rows(scene + "-tiles.csv") if r["method"] == "new"), key=lambda a: float(a["above"])
    )
    spot = (min(992, max(0, int(worst["x"]) - 444)), min(772, max(0, int(worst["y"]) - 134)))
    methods = ["base", "new"] if scene == "blind" else ["base", "prev", "new"]
    shutil.copyfile(movie(scene, "new"), source / (scene + "-auto.mp4"))
    if scene == "blind":
        shutil.copyfile(movie(scene, "base"), source / (scene + "-64.mp4"))
    enc = video(scene + "-comparison")
    snaps = {"monster": [104, 147], "duo": [60, 180], "blind": [16, int(worst["frame"])]}[scene]
    for i, arr in enumerate(zip(*(film(movie(scene, k)) for k in methods), strict=True)):
        imgs = [Image.fromarray(v) for v in arr]
        page = annotate(scene, i, imgs, reg[i], spot)
        enc.stdin.write(page.tobytes())
        if i in snaps:
            page.save(here / f"{scene}-F{i:03}.png")
        if i == snaps[-1]:
            overlay = box_map(imgs[-1], reg[i])
            overlay.save(here / f"{scene}-selection.png")
    finish(enc)


def verify():
    data = []
    for f in sorted(here.rglob("*.mp4")):
        info = json.loads(
            sp.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-show_entries",
                    "stream=nb_frames,duration,width,height,pix_fmt,avg_frame_rate",
                    "-of",
                    "json",
                    f,
                ]
            )
        )["streams"][0]
        frames_expected = (
            60 if f.relative_to(here).as_posix() in ("rapid/rejected.mp4", "rapid/repaired.mp4") else 240
        )
        assert tuple(int(info[k]) for k in ["width", "height", "nb_frames"]) == (
            1920,
            1080,
            frames_expected,
        )
        assert float(info["duration"]) == frames_expected / 24 and info["avg_frame_rate"] == "24/1"
        sp.run(
            ["ffmpeg", "-v", "error", "-xerror", "-threads", "2", "-i", f, "-f", "null", "-"], check=True
        )
        data.append(dict(path=str(f.relative_to(here)), **info, bytes=f.stat().st_size, sha256=sha(f)))
    csvout(here / "media.csv", data)
    print(len(data), "valid videos")


if __name__ == "__main__":
    source.mkdir(exist_ok=True)
    for scene in sys.argv[1:]:
        if scene == "classroom":
            classroom()
        elif scene == "check":
            verify()
        else:
            full(scene)
