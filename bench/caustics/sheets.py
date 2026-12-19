"""Compose annotated benchmark sheets from the original AgX PNGs. Scaling is for viewing only."""

import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from score import boxes, db, out, scenes

ink = "#eff2f6"
muted = "#acb7c9"
teal = "#71ddcc"
gold = "#f2b66f"
label = {"perfume_glass": "暗场香水", "whisky": "威士忌与冰块", "ring": "钻戒", "water": "水杯焦散"}
area = {
    "perfume_glass": ("瓶身透射", "倒影"),
    "whisky": ("冰与酒液", "杯底"),
    "ring": ("钻石切面", "戒圈反射"),
    "water": ("杯壁与水面", "桌面焦散"),
}


def text(draw, xy, value, sz=19, color=ink, bold=False):
    font = ImageFont.truetype("/System/Library/Fonts/Hiragino Sans GB.ttc", sz, index=int(bold))
    draw.text(xy, value, font=font, fill=color)


def openpng(path):
    return Image.open(path).convert("RGB")


def sheet(w, h):
    image = Image.new("RGB", (w, h), "#101722")
    return image, ImageDraw.Draw(image)


def delta(device):
    rect = (614, 350, 732, 400)
    ref = openpng(out / "reference/perfume_glass/ref.png").crop(rect)
    n = 8192 if device == "metal" else 4096
    root = out / "edge" if device == "metal" else Path("target")
    imgs = [ref] + [openpng(root / f"delta{k}.png") for k in [0, 1]]
    canvas, draw = sheet(1512, 648)
    text(draw, (28, 18), "暗场香水   /   零粗糙度玻璃的亮边", 27, bold=True)
    text(
        draw,
        (28, 66),
        f"{device.upper()}    ·    同机位 118 × 50 像素    ·    放大 4 倍    ·    无降噪    ·    下排为绝对误差 × 4",
        19,
        muted,
    )
    for j, im in enumerate(imgs):
        col = 28 + 488 * j
        head = ["Cycles   8192 spp", f"原 GGX   {n} spp", f"精确折射   {n} spp"][j]
        text(draw, (col, 112), head, 22, teal if j == 2 else ink, True)
        canvas.paste(im.resize((472, 200), Image.Resampling.NEAREST), (col, 155))
        if j:
            diff = np.asarray(im, dtype=float) - np.asarray(ref, dtype=float)
            err = Image.fromarray(np.uint8(np.clip(abs(diff) * 4, 0, 255)))
            canvas.paste(err.resize((472, 200), Image.Resampling.NEAREST), (col, 407))
            text(
                draw,
                (col, 365),
                f"{db((diff / 255) ** 2):.2f} dB    ·    红通道平均偏差 {diff[:, :, 0].mean():+.2f} 级",
                18,
            )
        else:
            full = openpng(out / "reference/perfume_glass/ref.png").crop((502, 228, 782, 516))
            d = ImageDraw.Draw(full)
            d.rectangle((112, 122, 230, 172), outline=gold, width=2)
            canvas.paste(full.resize((230, 237), Image.Resampling.LANCZOS), (col + 105, 370))
    canvas.save(out / f"perfume-{device}.png")


def read():
    with (out / "scores.csv").open() as f:
        return list(csv.DictReader(f))


def pick(rows, name, engine, tags=None, best=False):
    candidates = [
        r for r in rows if r["scene"] == name and r["engine"] == engine and (not tags or r["tag"] in tags)
    ]
    passed = [r for r in candidates if r["meets128"] == "True"]
    if not best and passed:
        return min(passed, key=lambda r: float(r["ms"]))
    return max(candidates, key=lambda r: float(r["PSNR"]))


def gallery(tags, filename, names=scenes, best=False, heading=None):
    rows = read()
    width = 464
    pad = 14
    step = width + pad
    canvas, draw = sheet(4 * step + 34, 122 + len(names) * 379)
    text(
        draw,
        (22, 16),
        "透射与焦散   /   " + (heading or "原路径 128 spp 同画质对照"),
        29,
        bold=True,
    )
    text(
        draw,
        (22, 68),
        "同一张 Cycles 8192 spp 原图评分。时间为热渲染毫秒。橙色表示至少一项未达原路径门槛。",
        20,
        muted,
    )
    for k, name in enumerate(names):
        y = 111 + k * 379
        text(
            draw,
            (22, y),
            label[name] + "    " + ("1280 × 720" if name == scenes[0] else "640 × 360"),
            20,
            teal,
            True,
        )
        choices = [
            None,
            pick(rows, name, "cycles"),
            pick(rows, name, "classic"),
            pick(rows, name, "nb", tags[name], best),
        ]
        for j, r in enumerate(choices):
            x = 22 + step * j
            path = out.parent / r["path"] if r else out / "reference" / name / "ref.png"
            pic = openpng(path)
            canvas.paste(pic.resize((width, 261), Image.Resampling.LANCZOS), (x, y + 69))
            title = ("Cycles 参考", "Cycles", "原路径", "实验路径")[j]
            s = r["spp"] if r else "8192"
            caption = title + "   " + s + " spp" + (f"   /   {float(r['ms']):.0f} ms" if r else "")
            valid = not r or r["meets128"] == "True"
            text(draw, (x, y + 34), caption, 19, ink if valid else gold)
            desc = f"{float(r['PSNR']):.2f} dB     SSIM {float(r['SSIM']):.5f}" if r else "无降噪、无自适应"
            text(draw, (x, y + 337), desc, 18, muted if valid else gold)
    canvas.save(out / filename)


def detail(name, tags, filename, best=False):
    rows = read()
    picks = [
        None,
        pick(rows, name, "cycles"),
        pick(rows, name, "classic"),
        pick(rows, name, "nb", tags, best),
    ]
    pics = [openpng(out.parent / r["path"] if r else out / "reference" / name / "ref.png") for r in picks]
    w = 424
    canvas, draw = sheet(4 * w + 40, 1020)
    text(draw, (24, 20), label[name] + "    /    局部对照", 28, bold=True)
    text(
        draw, (24, 68), "所有图统一使用 AgX。上下两组各自采用同一倍率，下排为第二组绝对误差 × 8。", 19, muted
    )
    for j, (pic, r) in enumerate(zip(pics, picks)):
        x = 25 + j * w
        s = r["spp"] if r else "8192"
        cap = ("Cycles 参考", "Cycles", "原路径", "实验路径")[j]
        text(draw, (x, 118), cap + "   " + s + " spp", 22, ink if j < 3 else teal, True)
        for m, rect in enumerate(boxes[name]):
            sub = pic.crop(rect)
            if m and j:
                arr = np.abs(np.array(sub, float) - np.array(pics[0].crop(rect), float))
                err = Image.fromarray(np.uint8((arr * 8).clip(0, 255)))
            tw, th = sub.size
            factor = min(403 / tw, 222 / th)
            dims = (round(tw * factor), round(th * factor))
            dest = (x + (400 - dims[0]) // 2, 199 + m * 284 + (222 - dims[1]) // 2)
            canvas.paste(sub.resize(dims, Image.Resampling.NEAREST), dest)
            text(
                draw,
                (x, 157 + 284 * m),
                area[name][m] + (f"   {float(r[['subject', 'secondary'][m]]):.2f} dB" if r else ""),
                19,
                muted,
            )
            if m and j:
                canvas.paste(err.resize(dims, Image.Resampling.NEAREST), (dest[0], dest[1] + 265))
        if not j:
            p = pic.resize((400, 225), Image.Resampling.LANCZOS)
            pd = ImageDraw.Draw(p)
            for b, color in zip(boxes[name], (teal, gold)):
                pd.rectangle(tuple(round(v * 400 / pic.width) for v in b), outline=color, width=2)
            canvas.paste(p, (x, 748))
    canvas.save(out / filename)


if __name__ == "__main__":
    first = {n: {"v1"} for n in scenes}
    second = {"water": {"v3"}, "perfume_glass": {"v3"}}
    optimized = {**{n: {"focus"} for n in scenes}, "perfume_glass": {"focusDelta"}}
    delta("metal")
    gallery(first, "round1.png", heading="第一轮    透射区域的自适应采样")
    gallery(second, "round2.png", ("perfume_glass", "water"), heading="第二轮    理想玻璃与接收面引导")
    gallery(
        {"perfume_glass": {"v4"}}, "round3.png", ("perfume_glass",), heading="第三轮    连续界面的条件分层"
    )
    gallery(optimized, "round4.png", heading="第四轮    试采样与理想界面")
    for name in scenes:
        detail(name, second.get(name, first[name]), name + "-detail.png")
