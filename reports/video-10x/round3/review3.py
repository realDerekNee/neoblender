"""Build review videos only from decoded, scored movies, with synchronized native crops."""

import shutil
import subprocess as sp
import sys

from PIL import Image, ImageDraw
from measure import film, movie, boxes, reference, out
from compare import label, WHITE, GREY, TEAL, BG, GOLD

N = 240
labels = ["原版 64 spp", "上轮", "本轮", "参考 256 spp"]
colors = [GOLD, GREY, TEAL, WHITE]
credits = {
    "classroom": "Classroom   /   Christophe Seux   /   CC0",
    "monster": "Metin Seven   /   Concept by Blake Stevenson   /   CC BY",
    "duo": "NeoBlender   /   Lacquer   /   Two moving objects",
}
titles = {"monster": "床下怪物", "classroom": "教室", "duo": "双漆球"}


def banner(i, scene, width, height, subtitle):
    im = Image.new("RGB", (width, height), BG)
    d = ImageDraw.Draw(im)
    label(d, (28, 36), "NEOBLENDER", 24, WHITE, mono=True, bold=True)
    label(d, (224, 34), titles[scene] + "    /    " + subtitle, 26, WHITE, bold=True)
    label(d, (width - 28, 35), f"F{i:03}   /   24 fps   /   1080p", 20, TEAL, mono=True, right=True)
    d.line((28, 69, width - 28, 69), "#384755", 2)
    label(d, (28, height - 27), credits[scene], 16, GREY)
    d.rectangle((width - 660, height - 29, width - 28, height - 25), fill="#394755")
    d.rectangle((width - 660, height - 29, width - 660 + round((i + 1) * 632 / N), height - 25), fill=TEAL)
    return im


def header(dst, x, t, c):
    d = ImageDraw.Draw(dst)
    d.rectangle((x, 86, x + 5, 109), fill=c)
    label(d, (x + 18, 98), t, 23, c, bold=True)


def zoom(im, x, y, w, h, s):
    return im.crop((x, y, x + w, y + h)).resize((w * s, h * s), Image.Resampling.NEAREST)


def rims(i, frames):
    # Still images add a separate 256-spp column. No interpolation of truth.
    still = len(frames) == 4
    w = 2488 if still else 1920
    v = banner(i, "monster", w, 1080, "轮廓细节  ·  原始像素放大 3 倍")
    d = ImageDraw.Draw(v)
    for r, name in enumerate(["眼睛", "手指", "背部"]):
        label(d, (16, 270 + r * 302), name, 20, WHITE, bold=True)
    for j, img in enumerate(frames):
        x = 78 + j * (604 if still else 610)
        header(
            v,
            x,
            ["原版 64 spp", "修前  /  深度重投影", "修后  /  分层取色与覆盖采样", "独立参考 256 spp"][j],
            colors[j],
        )
        for r, (key, (cx, cy, bw, bh)) in enumerate(boxes(i).items()):
            dx = 49 if key == "eye" else 8
            dy = 8 if key == "back" else 5
            v.paste(
                zoom(img, cx + bw // 2 - 99 + dx // 2, cy + bh // 2 - 49 + dy, 198, 98, 3), (x, 126 + r * 302)
            )
    return v


def layout(scene, i, frames, grades=False):
    isduo = scene == "duo"
    w, h = (928, 522) if isduo else (608, 342)
    ids = [0, 2] if isduo else [0, 1, 2]
    subtitle = {
        "monster": "全景与轮廓",
        "classroom": "窗光、前排座椅与桌面反射",
        "duo": "窗外反光板与地面倒影",
    }[scene]
    captions = ["原版 64 spp", "快速版", "高预算版"] if grades else labels
    if grades:
        subtitle = "同一机位，两档重算预算"
    v = banner(i, scene, 1920, 1080, subtitle)
    d = ImageDraw.Draw(v)
    for j, (idx, img) in enumerate(zip(ids, frames, strict=True)):
        x = 24 + j * (w + 16 if isduo else w + 24)
        header(v, x, captions[idx], colors[idx])
        v.paste(img.resize((w, h), Image.Resampling.LANCZOS), (x, 126))
        if isduo:
            label(d, (x, 675), "窗外反光板    /    1.45×", 20, colors[idx], bold=True)
            crop = img.crop((650, 306, 1290, 518)).resize((928, 307), Image.Resampling.NEAREST)
            v.paste(crop, (x, 700))
        elif scene == "monster":
            bx, by, _, _ = boxes(i)["eye"]
            label(d, (x, 502), "手指、眼睛与背部    /    原尺寸", 20, colors[idx], bold=True)
            v.paste(img.crop((bx - 242, by - 186, bx + 366, by + 304)), (x, 530))
        else:
            label(d, (x, 500), "百叶窗    /    原尺寸", 20, colors[idx], bold=True)
            v.paste(img.crop((296, 365, 904, 555)), (x, 525))
            label(d, (x, 743), "高光区域    /    原尺寸", 20, colors[idx], bold=True)
            # Sweep between the two highlights without a crop jump.
            t = min(1.0, max(0.0, (i - 104) / 40.0))
            u = t * t * (3 - 2 * t)
            xx = min(1312, max(0, round(1312 * (1 - u) + u * (340 + (i - 146) * 9.0))))
            v.paste(img.crop((xx, 824, xx + w, 1080)), (x, 768))
    return v


def write(i, scene, frames):
    output = banner(i, scene, 1968, 840, "局部对照    /    原尺寸")
    ref = Image.fromarray(reference(scene, i))
    for j, (idx, img) in enumerate([(0, frames[0]), (2, frames[-1]), (3, ref)]):
        x = 24 + j * 648
        header(output, x, labels[idx], colors[idx])
        if scene == "duo":
            for y, box in [(128, (654, 304, 1278, 516)), (355, (574, 550, 1198, 968))]:
                output.paste(img.crop(box), (x, y))
        else:
            output.paste(img.crop((316, 310, 940, 624)), (x, 128))
            output.paste(img.crop((1296, 760, 1920, 1080)), (x, 456))
    output.save(out / f"{scene}-F{i:03}.png")


def encoder(name):
    return sp.Popen(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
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
            out / (name + ".mp4"),
        ],
        stdin=sp.PIPE,
    )


def review(scene, name):
    (out / "sources").mkdir(exist_ok=True)
    for key in ["base", name] if scene == "duo" else [name]:
        shutil.copyfile(
            movie(scene, key), out / "sources" / f"{scene}-{'64' if key == 'base' else 'new'}.mp4"
        )
    keys = (["base"] if scene == "duo" else ["base", "old"]) + [name]
    processes = [encoder(scene + "-comparison")]
    if scene == "monster":
        processes.append(encoder("monster-zoom"))
    try:
        for i, raw in enumerate(zip(*(film(movie(scene, k)) for k in keys), strict=True)):
            images = [Image.fromarray(r) for r in raw]
            processes[0].stdin.write(layout(scene, i, images).tobytes())
            if scene == "monster":
                processes[1].stdin.write(rims(i, images).tobytes())
                if i in [104, 147]:
                    rims(i, [*images, Image.fromarray(reference(scene, i))]).save(
                        out / f"monster-F{i:03}.png"
                    )
            elif i == (59 if scene == "duo" else 16):
                write(i, scene, images)
    finally:
        for p in processes:
            p.stdin.close()
        for p in processes:
            assert p.wait() == 0
    assert i == 239


def grades():
    detail = movie("classroom", "classroom-detail")
    shutil.copyfile(detail, out / "sources/classroom-detail.mp4")
    proc = encoder("classroom-grades")
    try:
        tracks = [movie("classroom", "base"), movie("classroom", "classroom-fast"), detail]
        for i, raw in enumerate(zip(*(film(path) for path in tracks), strict=True)):
            images = [Image.fromarray(r) for r in raw]
            panel = layout("classroom", i, images, True)
            proc.stdin.write(panel.tobytes())
            if i == 16:
                panel.save(out / "classroom-grades-F016.png")
    finally:
        proc.stdin.close()
        assert proc.wait() == 0
    assert i == 239


if __name__ == "__main__":
    if sys.argv[1:] == ["grades"]:
        grades()
    else:
        review(*sys.argv[1:])
