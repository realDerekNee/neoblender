"""Compose annotated benchmark sheets from the original AgX PNGs. Scaling is for viewing only."""

import csv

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


def delta():
    rect = (614, 350, 732, 400)
    ref = openpng(out / "reference/perfume_glass/ref.png").crop(rect)
    n = 8192
    root = out / "cpu8192/perfume_glass"
    imgs = [ref] + [openpng(root / f"d{k}.png") for k in [0, 1]]
    canvas, draw = sheet(1512, 648)
    text(draw, (28, 18), "暗场香水   /   零粗糙度玻璃的亮边", 27, bold=True)
    text(
        draw,
        (28, 66),
        "CPU    ·    同机位 118 × 50 像素    ·    放大 4 倍    ·    无降噪    ·    下排为绝对误差 × 4",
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
    canvas.save(out / "perfume-edge.png")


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


def final_choices():
    """Median warm times, illustrated by the registered seed-42 frames."""
    with (out / "validation.csv").open() as f:
        validated = list(csv.DictReader(f))
    with (out / "replicates.csv").open() as f:
        reps = list(csv.DictReader(f))
    choices = {}
    for name in scenes:
        group = [r for r in validated if r["scene"] == name and r["passed"] == "3"]
        if not group:
            continue
        row = min(group, key=lambda r: float(r["experimental_ms"]))
        picks = [None]
        for kind, spp, ms in [
            ("cycles", row["cycles_spp"].split("/")[0], row["cycles_ms"]),
            ("classic", "128", row["original_ms"]),
            (row["variant"], row["spp"], row["experimental_ms"]),
        ]:
            img = next(
                r
                for r in reps
                if r["scene"] == name and r["stage"] == kind and r["spp"] == spp and r["seed"] == "42"
            )
            assert not img["miss128"]
            picks.append(dict(img, ms=ms, meets128="True"))
        choices[name] = picks
    return choices


def gallery(tags, filename, names=scenes, best=False, heading=None, variants=None, validated=None):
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
        "图像、采样上限和分数取种子 42，耗时为三个种子的热运行中位数。两侧各自通过同种子原路径 128 spp 的五项门槛。"
        if validated
        else "同一张 Cycles 8192 spp 原图评分。时间为热渲染毫秒。橙色表示至少一项未达原路径门槛。",
        20,
        muted,
    )
    for k, name in enumerate(names):
        y = 111 + k * 379
        text(
            draw,
            (22, y),
            (variants[k][1] if variants else label[name])
            + "    "
            + ("1280 × 720" if name == scenes[0] else "640 × 360"),
            20,
            teal,
            True,
        )
        choices = (
            validated[name]
            if validated
            else [
                None,
                pick(rows, name, "cycles"),
                pick(rows, name, "classic"),
                pick(rows, name, "nb", {variants[k][0]} if variants else tags[name], best),
            ]
        )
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


def detail(name, tags, filename, best=False, validated=None):
    rows = read()
    picks = (
        validated[name]
        if validated
        else [
            None,
            pick(rows, name, "cycles"),
            pick(rows, name, "classic"),
            pick(rows, name, "nb", tags, best),
        ]
    )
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


def directions():
    import json

    canvas, draw = sheet(1868, 1088)
    text(draw, (24, 14), "水杯   /   方向引导能减少多少噪声", 31, bold=True)
    text(
        draw,
        (24, 68),
        "同一焦散区、同一显示变换。前两排为两个随机种子的原始输出，末排为降噪后。数值越大越好。",
        19,
        muted,
    )
    with (out / "variance.csv").open() as f:
        stats = {v["variant"]: v for v in csv.DictReader(f) if v["scene"] == "water"}
    rows = read()
    box = boxes["water"][1]
    ref = openpng(out / "reference/water/ref.png")
    for k, (name, raw, den) in enumerate(
        [
            ("Cycles 参考    8192 spp", None, None),
            ("余弦采样    128 spp", "raw", "cosine"),
            ("16 spp 学习    共 128 spp", "short", "guide16"),
            ("32 spp 学习    共 128 spp", "test", "guide32"),
        ]
    ):
        x = 24 + k * 458
        text(draw, (x, 111), name, 21, teal if k == 3 else ink, True)
        row = next((r for r in rows if r["tag"] == den and r["scene"] == "water" and r["spp"] == "128"), None)
        for j, seed in enumerate((42, 171, 0)):
            y = 178 + j * 295
            if raw and seed:
                data = json.loads((out / f"probe/{raw}{seed}/water/results.json").read_text())[0]
                pic = openpng(data["png"])
            elif raw:
                pic = openpng(out.parent / row["path"])
            else:
                pic = ref
            if j == 1 and not k:
                full = pic.resize((430, 242), Image.Resampling.LANCZOS)
                ImageDraw.Draw(full).rectangle(
                    tuple(round(430 * v / pic.width) for v in box), outline=gold, width=2
                )
                canvas.paste(full, (x, y))
            else:
                canvas.paste(pic.crop(box).resize((430, 264), Image.Resampling.NEAREST), (x, y))
        if k:
            text(draw, (x, 145), f"双种子噪声   {float(stats[raw]['secondary']):.2f} dB", 16, muted)
            text(draw, (x, 733), f"降噪后对参考   {float(row['secondary']):.2f} dB", 17, muted)
        else:
            text(draw, (x, 733), "参考局部", 17, muted)
    canvas.save(out / "water-guide.png")


if __name__ == "__main__":
    first = {n: {"v1"} for n in scenes}
    second = {"water": {"v3"}, "perfume_glass": {"v3"}}
    optimized = {**{n: {"focus"} for n in scenes}, "perfume_glass": {"focusDelta"}}
    delta()
    gallery(
        {"perfume_glass": {"focusDelta"}},
        "perfume-focus.png",
        ("perfume_glass",),
        heading="香水    试采样与理想界面",
    )
    gallery(first, "round1.png", heading="第一轮    透射区域的自适应采样")
    gallery(second, "round2.png", ("perfume_glass", "water"), heading="第二轮    理想玻璃与接收面引导")
    gallery(
        {"perfume_glass": {"v4"}}, "round3.png", ("perfume_glass",), heading="第三轮    连续界面的条件分层"
    )
    gallery(optimized, "round4.png", heading="第四轮    试采样与理想界面")
    directions()
    variants = [
        ("cosine", "固定样本，余弦采样"),
        ("guide16", "固定样本，16 spp 学习"),
        ("guide32", "固定样本，32 spp 学习"),
    ]
    gallery(
        {},
        "round5.png",
        ("water",) * len(variants),
        heading="第五轮    水杯方向引导与降噪",
        variants=variants,
    )
    last = {n: {"guard"} for n in scenes}
    gallery(last, "round6a.png", heading="第六轮    保护间接玻璃光路")
    last["water"] = {"noguide"}
    gallery(last, "round6.png", heading="第六轮    保留暗部倒影，关闭方向引导")
    detail("perfume_glass", {"v3"}, "perfume-variance.png")
    passed = final_choices()
    if len(passed) == len(scenes):
        gallery({}, "matched.png", heading="原路径 128 spp 画质门槛    三个种子复核", validated=passed)
        for name in scenes:
            detail(name, None, name + "-detail.png", validated=passed)
