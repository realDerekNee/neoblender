"""Compose native images, nearest-neighbour crops and fixed-scale residuals."""

import csv

import numpy as np
from PIL import Image
from sheets import gold, muted, openpng, sheet, teal, text
from transport_score import blur, load, out, ref, root


def read():
    with (root / "scores.csv").open() as f:
        return {(r["tag"], int(r["spp"])): r for r in csv.DictReader(f)}


def image(row):
    return ref.folder / "ref.png" if row is None else out / row["png"]


def crop(path, window, scale):
    x, y, u, v = window
    return openpng(path).crop(window).resize(((u - x) * scale, (v - y) * scale), Image.Resampling.NEAREST)


def compare(file, title, subtitle, items):
    if None in items:
        print(f"Skipping incomplete panel {file}")
        return
    cols = 3
    cw = 532
    rh = 712
    canv, d = sheet(40 + cw * cols, 124 + rh * ((len(items) + cols - 1) // cols))
    text(d, (26, 16), title, 27, bold=True)
    text(d, (26, 60), subtitle, 17, muted)
    text(
        d,
        (26, 88),
        "上排为原图桌面裁区 ×3，下面为同区低频亮度残差 ×8。偏亮为暖色，偏暗为蓝色，参考取 Cycles 8192 A。",
        16,
        muted,
    )
    for i, (name, row) in enumerate(items):
        x, y = 26 + cw * (i % cols), 131 + rh * (i // cols)
        p = image(row)
        text(d, (x, y), name, 21, teal if i == 0 else gold if i + 1 == len(items) else "#e7edf5", True)
        if row:
            ms = f"{float(row['ms']):.0f} ms" if row["ms"] else "不计时"
            info = f"{row['spp']} spp  ·  {ms}  ·  桌面 {float(row['secondary']):.2f} / 低频 {float(row['table_lp']):.2f} dB"
        else:
            info = "8192 spp  ·  无降噪  ·  非自适应  ·  种子 117"
        text(d, (x, y + 36), info, 16, muted)
        canv.paste(crop(p, (312, 251, 480, 354), 3), (x, y + 67))
        v = blur(load(p) - ref.r)[251:354, 312:480] @ np.array([0.2126, 0.7152, 0.0722])
        rgb = np.maximum(0, v[..., None]) * [1.0, 0.54, 0.18] + np.maximum(0, -v[..., None]) * [
            0.22,
            0.67,
            1.0,
        ]
        diff = Image.fromarray(np.uint8(255 * np.clip(rgb * 8, 0, 1))).resize(
            (504, 309), Image.Resampling.NEAREST
        )
        canv.paste(diff, (x, y + 377))
        if row is None:
            text(d, (x + 23, y + 426), "残差读法", 21, bold=True)
            text(d, (x + 23, y + 473), "参考与自身相减为黑色。", 18, muted)
            text(d, (x + 23, y + 518), "橙色表示候选较亮", 18, "#ff9944")
            text(d, (x + 23, y + 554), "蓝色表示候选较暗", 18, "#50abff")
            text(d, (x + 23, y + 610), "只放大误差，原图未做额外滤波。", 17, muted)
    canv.save(root / file)


def native(file, title, items):
    canvas, d = sheet(1352, 80 + 438 * ((len(items) + 1) // 2))
    text(d, (24, 18), title, 26, bold=True)
    for i, (label, r) in enumerate(items):
        x, y = 24 + 664 * (i % 2), 73 + 438 * (i // 2)
        text(d, (x, y), label, 20, teal if i == 0 else "#e7edf5", True)
        tag = "8192 spp  ·  无降噪  ·  种子 117"
        if r:
            method = "无降噪" if r["denoiser"] == "none" else "OIDN"
            seconds = f"  ·  {float(r['ms']) / 1000:.3f} 秒" if r["ms"] else ""
            tag = f"{r['spp']} spp  ·  {method}  ·  种子 {r['seed']}{seconds}"
        text(d, (x, y + 31), tag, 16, muted)
        canvas.paste(openpng(image(r)), (x, y + 59))
    canvas.save(root / file)


def details(file, title, items):
    if None in items:
        print(f"Skipping incomplete panel {file}")
        return
    width, height = 402, 855
    canvas, d = sheet(width * len(items) + 26, 116 + height)
    text(d, (26, 16), title, 26, bold=True)
    text(
        d,
        (26, 61),
        "同一机位，杯口至杯底与桌面亮带均按最近邻放大两倍。数字取相对参考 A 的原图分数，括号内为低频分数。",
        17,
        muted,
    )
    for i, (label, r) in enumerate(items):
        x = 26 + i * width
        text(d, (x, 106), label, 20, teal if i < 2 else gold, True)
        line = "8192 spp  ·  无降噪  ·  种子 117"
        if r:
            method = "无降噪" if r["denoiser"] == "none" else "OIDN"
            line = f"{r['spp']} spp  ·  {method}  ·  种子 {r['seed']}"
        text(d, (x, 141), line, 16, muted)
        p = image(r)
        for y, box, name, key, lp in [
            (180, (173, 23, 359, 267), "杯壁", "subject", "glass_lp"),
            (717, (303, 251, 489, 354), "桌面", "secondary", "table_lp"),
        ]:
            canvas.paste(crop(p, box, 2), (x, y))
            score = f"{float(r[key]):.2f}  ({float(r[lp]):.2f}) dB" if r else "参考 A"
            text(d, (x, y + (box[3] - box[1]) * 2 + 6), name + "   " + score, 16, muted)
    canvas.save(root / file)


def profiles(items):
    # Post-hoc shape check, not a tuning signal. Account for the nonzero
    # shadow floor with the mean of both 10-row ends of the cross-section.
    canvas, d = sheet(1440, 962)
    text(d, (32, 20), "桌面焦散    /    亮带中段和末端有多宽", 28, bold=True)
    text(
        d,
        (32, 69),
        "每条剖面横向平均 11 列，纵向每 5 行一格。高度为 AgX 显示亮度（0–255）。线条不参与渲染和打分。",
        18,
        muted,
    )
    colors = [teal, "#a0acbe", gold, "#ed7f96"]
    table = []
    for k, x in enumerate((378, 421)):
        left = 36 + k * 700
        text(d, (left, 128), f"{'中段' if k == 0 else '末端'}     x = {x - 5} … {x + 5}", 21, bold=True)
        roi = (318, 250, 478, 360)
        canvas.paste(crop(image(items[0][1]), roi, 2), (left, 173))
        d.rectangle(
            (left + 2 * (x - 5 - roi[0]), 173, left + 2 * (x + 6 - roi[0]) - 1, 392), outline=teal, width=2
        )
        for j, (label, r) in enumerate(items):
            y = (load(image(r))[250:360, x - 5 : x + 6] @ np.array([0.2126, 0.7152, 0.0722])).mean(1) * 255
            a = y.reshape(22, 5).mean(1)
            peak = a.argmax()
            half = (a.max() + a[[0, 1, -2, -1]].mean()) / 2
            lo = np.flatnonzero(a[:peak] < half)[-1]
            hi = np.flatnonzero(a[peak + 1 :] < half)[0] + peak + 1
            start = lo + (half - a[lo]) / (a[lo + 1] - a[lo])
            end = hi - (half - a[hi]) / (a[hi - 1] - a[hi])
            width = (end - start) * 5
            table.append(
                dict(
                    x=x,
                    tag=r["tag"] if r else "A",
                    peak=round(a.max(), 4),
                    width_px=round(width, 4),
                    **{f"y{252 + 5 * m}": round(v, 4) for m, v in enumerate(a)},
                )
            )
            tx = left + 338
            if not j:
                text(d, (tx, 179), "图像", 16, muted)
                text(d, (tx + 164, 179), "峰值", 16, muted)
                text(d, (tx + 241, 179), "半高宽", 16, muted)
                for val in (60, 100, 140, 180, 220):
                    yy = 844 - (val - 60) * 2.45
                    d.line((left + 45, yy, left + 633, yy), fill="#2b3848", width=1)
                    text(d, (left, yy - 10), str(val), 16, muted)
                for i in range(0, 22, 3):
                    text(d, (left + 29 + i * 28, 855), str(252 + 5 * i), 16, muted)
                text(d, (left + 255, 890), "画面纵坐标 y（像素）", 16, muted)
            y0 = 222 + 45 * j
            for at, s in [(tx, label), (tx + 164, f"{a.max():.1f}"), (tx + 241, f"{width:.2f} px")]:
                text(d, (at, y0), s, 16, colors[j])
            pts = [(left + 45 + 28 * m, 844 - (v - 60) * 2.45) for m, v in enumerate(a)]
            d.line(pts, fill=colors[j], width=(8, 6, 4, 2)[j])
            for xx, yy in pts[j::4]:
                d.ellipse((xx - 4, yy - 4, xx + 4, yy + 4), fill=colors[j])
    with (root / "profile.csv").open("w") as f:
        write = csv.DictWriter(f, list(table[0]))
        write.writeheader()
        write.writerows(table)
    canvas.save(root / "profile.png")


def raw_pairs(samples):
    # Never infer variance from the residual against a single noisy reference.
    pairs = []
    for (a, n), row in samples.items():
        if not a.endswith("-42"):
            continue
        b = a[:-3] + "-171"
        if (b, n) not in samples:
            continue
        p = load(image(row))
        q = load(image(samples[b, n]))
        e = np.mean((p - q) ** 2, axis=-1) / 2
        pairs.append(
            {
                "spec": a[:-3],
                "spp": n,
                "full": e.mean(),
                "glass": e[23:267, 173:359].mean(),
                "table": e[251:354, 312:480].mean(),
                "streak": e[272:348, 354:467].mean(),
            }
        )
    if pairs:
        with (root / "variance.csv").open("w") as f:
            w = csv.DictWriter(f, list(pairs[0]))
            w.writeheader()
            w.writerows(pairs)


if __name__ == "__main__":
    r = read()
    raw_pairs(r)
    ref_a = ("Cycles 8192  ·  A", None)
    if ("independent", 8192) in r:
        ref_b = ("Cycles 8192  ·  B", r["independent", 8192])
        native("reference.png", "参考噪声检查    /    两个独立种子 · 640 × 360 原像素对照", [ref_a, ref_b])

    def item(label, tag, n):
        # A clean build uses no archive suffix. Only substitute the final
        # method, never silently re-label earlier experiments.
        key = (tag, n)
        if key not in r and ".vmap13." in tag:
            key = (tag.replace(".vmap13.", "."), n)
        return (label, r[key]) if key in r else None

    compare(
        "01-methods.png",
        "01    /    水杯地面焦散    ·    专用方法同采样上限",
        "640 × 360   /   种子 42   /   新内核各组阈值 0.020，4096 K 光路或 1024 K 流形种子   /   诊断轮，不报等质倍数",
        [
            ref_a,
            item("Cycles  ·  自适应", "cy-0.005-512-42", 512),
            item("原路径  ·  固定采样", "classic-512-42", 512),
            item("同内核  ·  关闭专用方法", "off.vmap6.a20-256_512-42", 512),
            item("牛顿求解  ·  方向提议", "manifold.k1024.vmap6.a20-256_512-42", 512),
            item("双向  ·  光源到针孔", "bidir.vmap6.a20-256_512-42", 512),
            item("世界坐标光子图", "photon.vmap6.a20-256_512-42", 512),
            item("六跳以内  ·  杯内复用", "through.vmap6.a20-256_512-42", 512),
            item("收窄核宽  ·  加倍光子量", "photon.g.vmap6.k8192.s12.a20-256_512-42", 512),
        ],
    )
    compare(
        "02-energy.png",
        "02    /    从桌面到杯内    ·    能量校正",
        "同一参考和裁区   /   下排光子图均为 16,777,216 条发射路径，含建图与降噪   /   种子 42",
        [
            ref_a,
            item("Cycles  ·  自适应", "cy-0.002-1536-42", 1536),
            item("原路径  ·  固定采样", "classic-960-42", 960),
            item("仅首个接收面", "photon.g.vmap6.k16384.s9.a8-960-42", 960),
            item("四层光子图  ·  未校正", "layered.vmap7.k16384.s9.j0.a8-512_960-42", 960),
            item("四层光子图  ·  法线与能量校正", "layered.vmap7.k16384.s9.j1.a8-512_960-42", 960),
        ],
    )
    compare(
        "03-strata.png",
        "03    /    玻璃反射与折射    ·    分层采样",
        "对照两组都使用同一张水杯模型，光子图逐帧重建   /   新内核阈值 0.006   /   种子 42",
        [
            ref_a,
            item("Cycles  ·  自适应", "cy-0.003-896-42", 896),
            item("原路径  ·  固定采样", "classic-960-42", 960),
            item("只对玻璃分支分层", "single.vmap8.t.a6-896-42", 896),
            item("四层光子图", "layered.vmap7.k16384.s8.j1.a6-768_896-42", 896),
            item("四层光子图  +  分支分层", "layered.vmap8.t.k16384.s8.j1.a6-512_896-42", 896),
        ],
    )
    compare(
        "04-sampling.png",
        "04    /    高采样上限    ·    观察水杯底和亮带边缘",
        "同一参考和裁区   /   原路径与新内核使用 0.003 的普通自适应   /   种子 42",
        [
            ref_a,
            item("Cycles  ·  自适应", "cy-0.0015-2304-42", 2304),
            item("原路径", "classic.a3-1536-42", 1536),
            item("新内核  ·  关闭专用方法", "off.vmap7.a3-1536-42", 1536),
            item("四层光子图", "layered.vmap7.k16384.s7.j1.a3-1536-42", 1536),
            item("四层光子图  ·  增加眼路径", "layered.vmap7.k16384.s7.j1.a3-2048-42", 2048),
        ],
    )
    compare(
        "05-depth.png",
        "05    /    逐项对照    ·    可复用的折射深度",
        "新内核均为 1536 spp 上限，阈值 0.008，每张图都重新建图。首层、四层、八层使用相同数量的光子。",
        [
            ref_a,
            item("Cycles  ·  自适应", "cy-0.002-1536-42", 1536),
            item("原路径", "classic.a3-1536-42", 1536),
            item("新内核  ·  关闭专用方法", "off.vmap9.h8-896_1536-42", 1536),
            item("仅单一玻璃波瓣", "single.vmap9.h8-896_1536-42", 1536),
            item("只覆盖桌面直视光路", "photon.g.vmap9.k16384.s7.j1.h8-896_1536-42", 1536),
            item("四层  ·  首块漫反射面", "layered.vmap9.k16384.s7.j1.h8-1536-42", 1536),
            item("八层  ·  多次漫反射", "cascade.vmap9.k16384.s7.j1.h8-896_1536-42", 1536),
            item("八层  ·  增加眼路径", "cascade.vmap9.k16384.s7.j1.h8-2048-42", 2048),
        ],
    )
    compare(
        "06-paired.png",
        "06    /    单独量光子图的作用    ·    同一合并追踪核",
        "三种新方法均为 1536 spp 上限，阈值 0.008。下排中、右两张只切换八层光子图，含建图时间。",
        [
            ref_a,
            item("Cycles  ·  自适应", "cy-0.002-1536-42", 1536),
            item("原路径", "classic.a3-1536-42", 1536),
            item("分步追踪  ·  八层光子图", "cascade.vmap9.k16384.s7.j1.h8-896_1536-42", 1536),
            item("合并追踪  ·  关闭光子图", "single.vmap13.f.h8-1536-42", 1536),
            item("合并追踪  ·  开启光子图", "cascade.vmap13.f.k16384.s7.j1.h8-1536-42", 1536),
        ],
    )

    def fused(seed, raw=False):
        tag = "cascade.vmap13.f.k32768.s5.n704.j1.h5" + (".u" if raw else "")
        return item(f"八层光子图  ·  种子 {seed}", f"{tag}-3072-{seed}", 3072)

    cy = item("Cycles  ·  自适应上限 8192", "cy-0.01-8192-42", 8192)
    old = item("原路径  ·  自适应", "classic.a3-2304-42", 2304)
    if cy and old and fused(42) and fused(42, True) and ("independent", 8192) in r:
        native(
            "native.png",
            "水杯    /    640 × 360 原像素    ·    对比两组独立参考与有无降噪",
            [ref_a, fused(42), ref_b, fused(42, True), cy, old],
        )
        details(
            "details.png",
            "杯口、液面、杯底和桌面焦散    /    原像素局部放大",
            [ref_a, ref_b, fused(42), fused(42, True)],
        )
        compare(
            "07-target.png",
            "07    /    以两次固定 8192 spp 的差异作检查",
            "原路径与 Cycles 均为自适应降噪图。下排中、右同为 33,554,432 条光源路径，704 × 704 × 8，核宽 0.5 格。",
            [
                ref_a,
                cy,
                old,
                ref_b,
                fused(42, True),
                fused(42),
            ],
        )
        compare(
            "08-seeds.png",
            "08    /    同一参数更换种子    ·    3072 spp 上限",
            "每一张候选均独立重建八层光子图，热计时含建图、追踪和降噪。下排三个种子未合成。",
            [ref_a, cy, old, *(fused(s) for s in (42, 171, 353))],
        )

        fixed = item("Cycles  ·  固定采样", "cy-raw-8192-42", 8192)
        if fixed:
            profiles(
                [
                    ("Cycles 8192 A", None),
                    ("Cycles 8192 B", ref_b[1]),
                    ("光子图 + OIDN", fused(42)[1]),
                    ("光子图无降噪", fused(42, True)[1]),
                ]
            )
            native(
                "matched-seed.png",
                "同种子实测    /    每行使用相同降噪开关，画面保持原像素",
                [
                    fixed,
                    fused(42, True),
                    cy,
                    fused(42),
                ],
            )
            compare(
                "09-final.png",
                "09    /    整帧实测    ·    固定与自适应采样",
                "种子 42，640 × 360，三次独立渲染，首帧单列，后两次取较慢值。参考 A 不计时。",
                [ref_a, fixed, old, cy, fused(42, True), fused(42)],
            )
