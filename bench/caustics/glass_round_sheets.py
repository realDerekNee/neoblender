"""Chinese comparison chart and 1:1 crops. PNGs are displays only. Scores always use the source films."""

import math

import numpy as np
from glass_edge import Y, profile_samples
from glass_round import out, read, root
from glass_score import regions
from glass_summary import collect, featured
from PIL import Image
from score import load
from sheets import area, gold, ink, label, muted, openpng, sheet, teal, text

blue = "#92b7ec"
line = "#283448"
dim = "#546982"


def speed(rows):
    old = [r for r in rows if r["policy"] == "same-tier"]
    strict = {r["scene"]: r for r in rows if r["policy"] == "old-tier"}
    assert len(old) == 4
    limit = max(10, 2 * math.ceil(max(float(r["ratio"]) for r in old) / 2))
    image, draw = sheet(1650, 930)
    text(draw, (51, 32), "玻璃与焦散    /    同画质首帧加速", 38, bold=True)
    text(
        draw,
        (53, 100),
        "原分辨率    ·    Cycles 自适应同一档为 1×    ·    参考图为独立种子固定 8192 spp",
        22,
        muted,
    )
    for x, c, val in ((1156, blue, "上一轮"), (1353, teal, "本轮")):
        draw.rounded_rectangle((x, 56, x + 38, 68), 6, fill=c)
        text(draw, (x + 54, 45), val, 22, c, True)
    xstart, end = 427, 1250
    text(draw, (1411, 157), "五项均无回退", 20, ink, True)
    draw.line((1365, 150, 1365, 790), fill=line, width=2)

    def loc(a):
        return xstart + round((end - xstart) * a / limit)

    for i in range(0, limit + 1, 2):
        x = loc(i)
        draw.line((x, 201, x, 790), fill=gold if i == 10 else line, width=2)
        text(draw, (x - 12, 158), f"{i}×" if i != 10 else "10× 目标", 20, gold if i == 10 else muted, i == 10)
    for i, r in enumerate(old):
        n = r["scene"]
        src = next(p for p in read(root / "quality.csv") if p["scene"] == n and p["w"] == r["w"])
        reference = openpng(out / src["ref"])
        y = 216 + 148 * i
        image.paste(reference.resize((160, 90), Image.Resampling.LANCZOS), (53, y + 4))
        text(draw, (240, y + 1), label[n], 23, ink, True)
        text(draw, (240, y + 39), f"{r['w']} × {int(r['w']) * 9 // 16}", 17, muted)
        text(draw, (240, y + 70), f"上限 {r['cap']} spp", 17, muted)
        for j, (key, c) in enumerate((("old_ratio", blue), ("ratio", teal))):
            a = float(r[key])
            x = loc(a)
            v = y + 10 + 47 * j
            draw.rounded_rectangle((xstart, v, x, v + 24), 6, fill=c)
            # Long bars have their value inside the bar so that the
            # vertical target never crosses the label of a near miss.
            if abs(x - loc(10)) < 115 or x > end - 32:
                draw.rounded_rectangle((x - 112, v - 5, x + 1, v + 29), 5, fill=c)
                text(draw, (x - 104, v - 6), f"{a:.2f}×", 24, "#101722", True)
            else:
                draw.rectangle((x + 6, v - 5, x + 113, v + 32), fill="#101722")
                text(draw, (x + 15, v - 6), f"{a:.2f}×", 25, c, True)
        vstrict = float(strict[n]["ratio"])
        text(draw, (1423, y + 28), f"{vstrict:.2f}×", 28, ink, True)
        if i < 3:
            draw.line((51, y + 120, 1594, y + 120), fill=line)
    draw.line((51, 813, 1594, 813), fill=line, width=2)
    text(
        draw,
        (53, 837),
        "两轮均通过相同的 Cycles 五项门槛。右列另要求五项分数都不低于上一轮 Neo，未改善时沿用旧版。",
        20,
        ink,
    )
    text(
        draw,
        (53, 874),
        "Mac mini   /   Metal    ·    计入首帧准备与降噪    ·    水杯另查 11 项    ·    提高 Cycles 档位后的倍数单列于报告",
        19,
        muted,
    )
    image.save(root / "speed.png")


def frame_row(row, frames):
    n = row["scene"]
    records = [r for r in frames if r["scene"] == n and r["w"] == row["w"]]
    prev = next(r for r in records if r["role"] == "previous")
    origin = next((r for r in records if r["role"] == "original"), None)
    trial = next(r for r in records if r["tag"] == row["tag"])
    cy = next(r for r in records if r["role"] == "cycles" and r["cap"] == row["cap"])
    return [
        (ink, "Cycles 固定 8192", None, prev["ref"]),
        (gold, f"Cycles 自适应 ≤ {cy['cap']}", cy, cy["png"]),
        (muted, "原路径", origin, origin["png"] if origin else ""),
        (blue, "上一轮", prev, prev["png"]),
        (teal, "本轮" if trial != prev else "本轮沿用上一轮", trial, trial["png"]),
    ]


def comparison(row, frames, extra=""):
    n = row["scene"]
    w = int(row["w"])
    h = w * 9 // 16
    rr = frame_row(row, frames)
    canvas, draw = sheet(1944, 1038)
    suffix = "    /    对上一轮五项无回退" if extra == "-protected" else ""
    text(draw, (31, 18), f"{label[n]}    /    {w} × {h}{suffix}", 31, bold=True)
    text(
        draw,
        (31, 75),
        "全图缩览    ·    下方两个局部均为原像素    ·    时间含本帧准备与降噪    ·    所有 PSNR 以最左图为基准",
        20,
        muted,
    )
    text(draw, (1490, 28), f"同档五项通过    {float(row['ratio']):.2f}×", 28, teal, True)
    for i, (color, heading, r, png) in enumerate(rr):
        x = 32 + 380 * i
        text(draw, (x, 141), heading, 22, color, True)
        if not png:
            text(draw, (x, 185), "未测", 20, muted)
            continue
        desc = (
            "固定参考    ·    种子 117"
            if r is None
            else f"{float(r['first_ms']) / 1000:.3f} s    ·    {float(r['psnr']):.3f} dB"
        )
        text(draw, (x, 183), desc, 20, muted)
        film = openpng(out / png)
        assert film.size == (w, h)
        canvas.paste(film.resize((360, 203), Image.Resampling.LANCZOS), (x, 231))
        for j, box in enumerate(regions(n, w)):
            l, t, rt, bt = box
            if w == 1920 and n == "water" and j == 1:
                cx, cy = 1184, 915
            elif w == 1920 and n == "ring" and j == 1:
                # The exact ROI centre is the opening in the band.
                cx, cy = 876, 812
            else:
                cx, cy = (l + rt) // 2, (t + bt) // 2
            l = max(0, min(cx - 180, w - 360))
            t = max(0, min(cy - 105, h - 210))
            y = 497 + j * 284
            sub = area[n][j]
            if r is not None:
                k = ("subject", "receiver")[j]
                sub += f"   /   ROI {float(r[k]):.2f} dB"
            text(draw, (x, y - 43), sub, 19, color)
            canvas.paste(film.crop((l, t, l + 360, t + 210)), (x, y))
    text(draw, (31, 1004), "局部数值取预登记的完整区域。并排图截取该区域附近 360 × 210 像素。", 16, muted)
    if float(row["qualified_ms"]) != float(rr[1][2]["first_ms"]):
        ctl = next(
            p
            for p in frames
            if p["scene"] == n
            and p["w"] == row["w"]
            and p["role"] == "cycles"
            and float(p["first_ms"]) == float(row["qualified_ms"])
        )
        note = (
            f"计时按也通过此门槛的更快对照    Cycles ≤ {ctl['cap']}    {float(ctl['first_ms']) / 1000:.3f} s"
        )
        text(draw, (1045, 1001), note, 18, gold)
    canvas.save(root / f"{n}-{w}{extra}.png")


def widths(edges, tag, group):
    return next(
        float(r["median_delta_width"])
        for r in edges
        if r["group"] == group and r["side"] == "both" and r["tag"] == tag
    )


def edge_chart(row, frames):
    rr = frame_row(row, frames)
    edges = read(root / "edge.csv")
    drawn = [rr[i] for i in (0, 3, 4)]
    y = np.stack([load(out / png) @ Y for _, _, _, png in drawn])
    raw, curves = profile_samples(y, ["ref", "old", "trial"], False, 3)
    assert len(raw) == 426
    canvas, draw = sheet(1670, 1016)
    text(draw, (44, 23), "水杯    /    1080p 焦散亮带的右端", 32, bold=True)
    text(
        draw,
        (44, 83),
        "固定 8192 参考    ·    10% 至 90% 过渡宽度    ·    先对每条边求差，再取中位数    ·    负数表示更窄",
        21,
        muted,
    )
    for i, (c, name, f, p) in enumerate(drawn):
        x = 46 + i * 536
        text(draw, (x, 146), name, 24, c, True)
        film = openpng(out / p)
        canvas.paste(film.crop((886, 788, 1390, 1058)), (x, 194))
        draw.rectangle(
            (x + 1249 - 886, 194 + 842 - 788, x + 1273 - 886, 194 + 1020 - 788), outline=gold, width=2
        )
        if i:
            detail = f"右端 {widths(edges, f['tag'], 'right9'):+.3f} px     全段 {widths(edges, f['tag'], 'all'):+.3f} px"
        else:
            detail = "黄色框标出右侧 9 个采样位置"
        text(draw, (x, 485), detail, 21, c)
    text(draw, (46, 560), "右端 9 条剖面的平均亮度    /    曲线按原坐标画出，未对齐峰值", 22, ink, True)
    val = np.mean([a for col, a in curves.items() if 1249 <= col <= 1273], axis=0)
    assert val.shape == (3, 223)
    lo = math.floor(val.min() * 20) / 20
    hi = math.ceil(val.max() * 20) / 20
    x0, x1 = 115, 1608

    def py(t):
        return round(905 - (t - lo) / (hi - lo) * 266)

    for t in np.linspace(lo, hi, 5):
        draw.line((x0, py(t), x1, py(t)), fill=line, width=1)
        text(draw, (43, py(t) - 13), f"{t:.2f}", 17, muted)
    for i, (color, name, f, p) in enumerate(drawn):
        points = [(round(x0 + k * (x1 - x0) / 222), py(a)) for k, a in enumerate(val[i])]
        draw.line(points, fill=color, width=(6, 4, 2)[i])
        if i == 0:
            for x, y0 in points[::8]:
                draw.ellipse((x - 4, y0 - 4, x + 4, y0 + 4), fill=color)
    for v in range(-90, 91, 30):
        xx = round(x0 + (111 + v) * (x1 - x0) / 222)
        text(draw, (xx - 15, 920), str(v), 17, muted)
    text(
        draw,
        (44, 964),
        "横轴为相对采样中心的垂直像素，纵轴为 AgX 亮度。右端取 18 条边，全段取 142 条边。",
        18,
        muted,
    )
    canvas.save(root / "edge.png")


def main():
    rows = collect()
    frames = read(root / "quality.csv")
    speed(rows)
    for r in rows:
        if r["ratio"] and ((r["w"] == "1920" and r["policy"] == "protect") or r["policy"] == "old-tier"):
            comparison(r, frames, "-protected")
        if r["policy"] == "matched" and r["w"] != "1920" and r["ratio"]:
            fixed = next(v for v in rows if v["scene"] == r["scene"] and v["policy"] == "same-tier")
            if r["cap"] != fixed["cap"]:
                comparison(r, frames, "-highest")
    for r in featured(rows):
        if not r["ratio"]:
            continue
        comparison(r, frames)
        if r["policy"] in ("sharp", "verified"):
            edge_chart(r, frames)


if __name__ == "__main__":
    main()
