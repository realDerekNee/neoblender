"""Side-by-side films from the decoded 24 fps streams. No interpolation."""

import json
import sys
from PIL import Image, ImageDraw
from gate8 import p, r, attempt, assess6
from ship import decode
from review7 import encoder
from compare import BG, WHITE, GREY, TEAL, GOLD, label


def details(scene, i, slow=False):
    if scene == "classroom":
        return [(1456, 766, 464, 296, "前排倒影"), (1456, 144, 464, 296, "右窗")]
    if slow:
        return [(min(1456, 900 + i), 364, 464, 230, "座舱亮边")]
    return [(836, 306, 928, 308, "金属区")]


def compare(i, views, scene, variant, wall, restart=None):
    base = float(assess6.stock_time[scene]["success"])
    slow = restart is not None
    card = Image.new("RGB", (1920, 1080), BG)
    d = ImageDraw.Draw(card)
    head = "CLASSROOM" if scene == "classroom" else "RACE SPACESHIP"
    label(d, (24, 40), f"NEOBLENDER     /     08     /     {head}", 25, WHITE, bold=True, mono=True)
    text = "1920 × 1080    ·    同步 24 fps    ·    下排为原始像素"
    if slow:
        text = f"F{restart:03} 恢复    ·    1/4 速度    ·    画面重复，无插帧"
    label(d, (1550, 37), text, 21, GREY, right=True)
    label(d, (1896, 40), f"F{i:03}  /  239", 24, GOLD if i == restart else WHITE, right=True, mono=True)
    d.line((24, 74, 1896, 74), "#354353", 3)
    d.line((24, 74, 24 + round(1872 * i / 239), 74), TEAL, 3)
    for col, buf in enumerate(views):
        x = 24 + 944 * col
        frame = Image.fromarray(buf)
        title = "逐帧渲染   ·   64 spp" if col == 0 else variant
        label(d, (x, 112), title, 25, [GOLD, TEAL][col], bold=True)
        label(
            d,
            (x + 928, 112),
            f"{base:.2f} s" if col == 0 else f"{wall:.2f} s   /   {base / wall:.2f}×",
            22,
            WHITE,
            mono=True,
            right=True,
        )
        if slow:
            card.paste(frame.crop((836, 306, 1764, 614)), (x, 146))
        else:
            card.paste(frame.resize((928, 522), Image.Resampling.LANCZOS), (x, 144))
        for k, (u, v, w, h, caption) in enumerate(details(scene, i, slow)):
            line = [TEAL, GOLD][k]
            if slow:
                box = (x + u - 836, 146 + v - 306, x + u - 836 + w, 146 + v - 306 + h)
            else:
                box = (
                    x + round(u * 928 / 1920),
                    144 + round(v * 522 / 1080),
                    x + round((u + w) * 928 / 1920),
                    144 + round((v + h) * 522 / 1080),
                )
            d.rectangle(box, outline=line, width=2)
            tile = frame.crop((u, v, u + w, v + h))
            if slow:
                tile = tile.resize((928, h * 2), Image.Resampling.NEAREST)
            top = 513 if slow else 706
            label(d, (x + k * w, top - 22), caption + ("   2×" if slow else "   1×"), 19, line)
            card.paste(tile, (x + k * w, top))
    credit = (
        "Christophe Seux    /    CC0"
        if scene == "classroom"
        else "Alessandro Chiffi    /    ONdata Studio    /    CC BY"
    )
    note = "左侧为原版成功耗时，右侧包含所有重试和编码"
    if slow:
        reason = "主动中断" if restart == 120 else "自然中断"
        note = reason + ("   ·   恢复前" if i < restart else "   ·   从断点重新渲染")
    label(d, (24, 1046), note, 20, GOLD if i == restart else GREY)
    label(d, (1896, 1046), credit, 19, GREY, right=True)
    return card


def review(tag, output, title, slow=False):
    info = json.loads((p / (tag + "-video.json")).read_text())
    scene = info["scene"]
    old = assess6.stock_file[scene]
    spans = []
    if slow:
        assert scene == "blind"
        # Include a natural restart where available and the deliberate mid-shot interruption.
        points = sorted(set(v["first"] for v in info["attempts"] if v["first"] > 0))
        assert 120 in points
        # Adjacent recoveries share a continuous excerpt.
        for point in points:
            if spans and point < spans[-1][0] + 24:
                continue
            start = max(0, min(point - 12, 216))
            if spans:
                start = max(start, spans[-1][0] + 24)
            if start > 216:
                raise ValueError("insufficient tail for another excerpt")
            spans.append((start, point))
    snaps = [16, 103, 229] if scene == "classroom" else [16, 120, 201, 219]
    with encoder(p / (output + ".mp4")) as movie:
        count = 0
        for i, views in enumerate(zip(decode(old), decode(p / (tag + ".mp4")), strict=True)):
            if slow:
                for start, point in spans:
                    if start <= i < start + 24:
                        point = max((x for x in points if start <= x <= i), default=point)
                        card = compare(i, views, scene, title, info["wall"], point)
                        if i == point:
                            card.save(p / f"{output}-F{i:03}.png")
                        blob = card.tobytes()
                        for _ in range(4):
                            movie.stdin.write(blob)
                            count += 1
            else:
                card = compare(i, views, scene, title, info["wall"])
                if i in snaps:
                    card.save(p / f"{output}-F{i:03}.png")
                movie.stdin.write(card.tobytes())
                count += 1
    assert movie.returncode == 0 and count == (96 * len(spans) if slow else 240)
    (p / (output + "-review.json")).write_text(
        json.dumps(
            dict(tag=tag, file=output, title=title, frames=count, restarts=spans), ensure_ascii=False
        )
        + "\n"
    )


def diagnostics():
    rec, _ = attempt("mixed", "classroom", 103)
    file = r / "mixed" / rec["name"]
    card = Image.new("RGB", (1920, 1080), BG)
    d = ImageDraw.Draw(card)
    label(d, (36, 42), "CLASSROOM     /     F103     /     同一批光路", 28, WHITE, bold=True)
    label(d, (1884, 42), "前排反射轮廓    ·    原尺寸 2×    ·    AgX", 22, GREY, right=True)
    d.line((36, 79, 1884, 79), "#344050", 3)
    for j, (ext, caption) in enumerate(
        [
            ("unfiltered1", "仅当帧"),
            ("unfiltered0", "加入时间复用"),
            ("local", "仅当帧 + 降噪"),
            ("rgba", "时间复用 + 降噪"),
        ]
    ):
        img = Image.frombytes("RGBA", (1920, 1080), file.with_suffix("." + ext).read_bytes())
        tile = img.crop((1456, 862, 1912, 1062)).resize((912, 400), Image.Resampling.NEAREST)
        x = 36 + (j % 2) * 936
        y = 139 + (j // 2) * 466
        card.paste(tile, (x, y))
        label(d, (x, y - 26), caption, 23, [GOLD, TEAL][j % 2], bold=True)
    label(d, (36, 1048), "低采样对照    ·    其余两机位与独立 256 spp 终点统计见报告", 20, GREY)
    label(d, (1884, 1048), "Classroom    /    Christophe Seux    /    CC0", 20, GREY, right=True)
    card.save(p / "diagnostic-F103.png")


def contact(tag, frame):
    from gate8 import pixels, native

    card = Image.new("RGB", (1920, 1080), BG)
    d = ImageDraw.Draw(card)
    label(d, (36, 42), f"CLASSROOM     /     F{frame:03}     /     前排倒影", 28, WHITE, bold=True)
    label(d, (1884, 42), "同一机位    ·    编码前    ·    最近邻 2×", 22, GREY, right=True)
    d.line((36, 79, 1884, 79), "#344050", 3)
    scene = "classroom"
    views = [
        ("独立参考   ·   256 spp", assess6.read("truth", scene, frame)[0]),
        ("原版   ·   64 spp", native("base64", scene, frame)),
        ("三组终点复用   ·   诊断版", pixels("mixed", scene, frame)),
        ("自动回退   ·   " + tag, pixels(tag, scene, frame)),
    ]
    for j, (title, img) in enumerate(views):
        x = 36 + (j % 2) * 936
        y = 139 + (j // 2) * 466
        tile = Image.fromarray(img[862:1062, 1456:1912]).resize((912, 400), Image.Resampling.NEAREST)
        card.paste(tile, (x, y))
        label(d, (x, y - 26), title, 23, [WHITE, GOLD, GREY, TEAL][j], bold=True)
    label(d, (36, 1048), "裁切区域    x 1456–1911    y 862–1061    ·    原图宽 1920 像素", 20, GREY)
    label(d, (1884, 1048), "Classroom    /    Christophe Seux    /    CC0", 20, GREY, right=True)
    card.save(p / f"{tag}-front-F{frame:03}.png")


def corrections(tag):
    import numpy as np

    points = json.loads((p / (tag + "-video.json")).read_text())["scan"][0]
    with np.load(p / (tag + "-checks.npz")) as z:
        stack = z["inputs"]
    assert len(points) == 3
    card = Image.new("RGB", (1920, 1080), BG)
    d = ImageDraw.Draw(card)
    label(d, (36, 41), "CLASSROOM    /    编码前的局部亮度突变", 27, WHITE, bold=True)
    label(d, (1884, 41), "320 × 180 灰度检查图    ·    同一位置", 22, GREY, right=True)
    for j, name in enumerate(("前一帧", "首次输出", "重新追踪后", "后一帧")):
        label(d, (36 + j * 467, 104), name, 21, (WHITE, GOLD, TEAL, WHITE)[j], bold=True)
    for k, i in enumerate(points):
        y = 130 + 300 * k
        for col, (idx, t) in enumerate(((0, i - 1), (0, i), (-1, i), (0, i + 1))):
            v = Image.fromarray(stack[idx, t]).convert("RGB").resize((448, 252), Image.Resampling.BILINEAR)
            x = 36 + 467 * col
            card.paste(v, (x, y))
            label(d, (x, y + 270), f"F{t:03}", 19, GREY, mono=True)
    label(d, (1884, 1045), "Classroom    /    Christophe Seux    /    CC0", 20, GREY, right=True)
    card.save(p / (tag + "-repair.png"))


if __name__ == "__main__":
    if sys.argv[1] == "--repair":
        corrections(sys.argv[2])
    elif sys.argv[1] == "--contact":
        for frame in (16, 103, 229):
            contact(sys.argv[2], frame)
    elif sys.argv[1] == "--diagnose":
        diagnostics()
    else:
        review(*sys.argv[1:4], slow="--slow" in sys.argv)
