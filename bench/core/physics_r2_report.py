"""Render the official R2 tables as figures, without making a timing claim.

Run accept.py --score and boundary.py --score on the raw bundle first.
Arguments: path to raw results, path to report with previous-boundary.csv.
"""

import csv
import json
import math
import sys
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FG, SOFT, MINT, GOLD = "#f2f7ff", "#afc3d5", "#75e6cd", "#ffb977"
BG, PANEL = "#101924", "#19293a"
TABLES = [
    "summary",
    "checks",
    "cycles",
    "energy",
    "needle",
    "pilot",
    "pilot-tiles",
    "boundary",
]
SEEDS = (233, 9941)
SIZES = (62, 63, 64, 65, 96, 192)


def read(path):
    with path.open() as file:
        return list(csv.DictReader(file))


def canvas(w, h):
    panel = Image.new("RGB", (w, h), BG)
    draw = ImageDraw.Draw(panel)

    def text(x, y, s, size=24, color=FG, bold=False, anchor="lm"):
        font = ImageFont.truetype(
            "/System/Library/Fonts/Hiragino Sans GB.ttc", size, index=int(bold)
        )
        assert draw.textlength(s, font=font) <= (w - x if anchor == "lm" else x)
        draw.text((x, y), s, fill=color, font=font, anchor=anchor)

    return panel, draw, text


def comparison(root, probe, dest):
    comparisons = {(r["profile"], r["case"]): r for r in read(probe / "cycles.csv")}
    assert len(comparisons) == 18
    # Every tile in the same row shares a single explicit linear white point.
    examples = [
        ("cornell", "康奈尔盒", 0.5),
        ("bounce", "平面镜反射", 0.06),
        ("clamp100", "高亮白炉", 110),
        ("port2", "玻璃焦散 · 2", 0.006),
        ("port60", "玻璃焦散 · 60", 0.14),
    ]
    im, draw, text = canvas(2016, 1770)
    text(42, 58, "同设置下的光照与误差", 44, FG, True)
    text(
        1970,
        58,
        "NEOBLENDER   /   METAL       +       CYCLES   /   CPU",
        24,
        MINT,
        True,
        "rm",
    )
    text(
        44,
        120,
        "每行共用一个线性白点。两种子先平均再显示，差图为线性 RGB 绝对差乘 4。图中比例为全图 NRMSE，上限 6%。",
        25,
        SOFT,
    )
    for j, (x, title) in enumerate(((337, "物理档"), (1175, "产品档"))):
        for k, label in enumerate(["NeoBlender", "Cycles", "误差 × 4"]):
            text(
                x + 268 * k + 128,
                191,
                f"{title}   /   {label}" if k < 2 else label,
                23,
                MINT if not j else FG,
                True,
                "mm",
            )
    for i, (case, label, white) in enumerate(examples):
        y = 221 + 288 * i
        draw.rounded_rectangle((26, y, 1989, y + 271), radius=15, fill=PANEL)
        text(48, y + 44, label, 30, FG, True)
        for j, (x, profile) in enumerate(((337, "physics"), (1175, "product"))):
            ref = root / "cycles" / profile
            plan = json.loads((ref / "plan.json").read_text())["cases"]
            rec = comparisons[profile, case]
            spec = plan[f"{case}_{SEEDS[0]}"]
            w, h = spec["w"], spec["h"]

            def avg(folder, case=case, h=h, w=w):
                frames = [
                    np.fromfile(folder / f"{case}_{s}.f32", "<f4")
                    .astype(float)
                    .reshape(h, w, 3)
                    for s in SEEDS
                ]
                return np.mean(frames, axis=0)

            neo = avg(probe / profile / probe.name)
            cyc = avg(ref)
            difference = np.abs(neo - cyc)
            rms = 100 * math.sqrt(np.mean(difference**2) / np.mean(cyc**2))
            assert abs(rms - float(rec["nrmse_pct"])) < 1e-8 and np.isfinite(rms)
            if not j:
                text(49, y + 93, f"{case}    /    {w} × {h}", 21, SOFT)
                text(49, y + 128, f"2 × {spec['spp']} spp", 20, SOFT)
                text(49, y + 164, f"白点   {white:g}", 20, SOFT)
            text(49, y + 205 + j * 37, ["物理档", "产品档"][j], 21, SOFT)
            text(
                294,
                y + 205 + j * 37,
                f"{rms:.3f}%",
                24,
                MINT if rms <= 6 else GOLD,
                True,
                "rm",
            )
            scale = 256 // max(w, h)
            for col, buffer in enumerate([neo, cyc, 4 * difference]):
                lin = np.clip(buffer / white, 0, 1)
                display = np.where(
                    lin <= 0.0031308, 12.92 * lin, 1.055 * lin ** (1 / 2.4) - 0.055
                )
                image = Image.fromarray(np.rint(255 * display).astype("uint8"))
                image = image.resize((w * scale, h * scale), Image.Resampling.NEAREST)
                im.paste(
                    image,
                    (
                        x + 268 * col + (256 - image.width) // 2,
                        y + (272 - image.height) // 2,
                    ),
                )
    text(
        44,
        1707,
        "放大采用最近邻，显示用 sRGB 曲线。白点仅影响这张图。所有分数由原始线性浮点图计算，未降噪、未启用自适应。",
        23,
        SOFT,
    )
    im.save(dest / "compare.png")


def noise(root, probe, dest):
    # Absolute half-differences and absolute cross-engine differences share
    # the same scale. Use linear RGB for all RMS calculations, like accept.py.
    tiles = ("Neo 种子半差", "Cycles 种子半差", "双种子均值之差")
    im, draw, text = canvas(1590, 1160)
    text(48, 60, "玻璃后方的采样误差", 43, FG, True)
    text(1535, 61, "物理档    /    40 × 40    /    512 spp × 2", 24, MINT, True, "rm")
    text(
        48,
        123,
        "每行先按 Cycles 均值图的 RMS 归一。下方数字采用线性 RGB，两个种子的半差只能粗估噪声。",
        24,
        SOFT,
    )
    for j, name in enumerate(tiles):
        text(516 + 394 * j, 195, name, 25, FG, True, "mm")
    for i, case in enumerate(["port2", "port60"]):
        frames = []
        for d in [probe / "physics" / probe.name, root / "cycles/physics"]:
            a, b = (
                np.fromfile(d / f"{case}_{seed}.f32", "<f4")
                .astype(float)
                .reshape(40, 40, 3)
                for seed in SEEDS
            )
            frames.append(((a + b) * 0.5, (a - b) * 0.5))
        (neo, x), (cycles, y) = frames
        denom = np.sqrt(np.mean(cycles**2))
        fields = [x / denom, y / denom, (neo - cycles) / denom]
        values = [100 * np.sqrt(np.mean(v**2)) for v in fields]
        common = math.hypot(values[0], values[1])
        top = 229 + i * 408
        draw.rounded_rectangle((32, top - 7, 1558, top + 390), radius=14, fill=PANEL)
        text(60, top + 58, case, 38, FG, True)
        text(60, top + 112, "接收面反照率", 21, SOFT)
        text(60, top + 151, ["0.02", "0.60"][i], 26, FG, True)
        text(60, top + 246, "合成噪声估计", 21, SOFT)
        text(60, top + 293, f"{common:.3f}%", 28, MINT, True)
        for j, v in enumerate(fields):
            display = np.sqrt(np.clip(np.mean(abs(v), axis=-1) / 0.6, 0, 1))[..., None]
            a = display * np.array([119, 240, 209] if j < 2 else [255, 188, 116])
            tile = Image.fromarray(np.rint(a).astype("uint8")).resize(
                (320, 320), Image.Resampling.NEAREST
            )
            cx = 516 + 394 * j
            im.paste(tile, (cx - 160, top + 11))
            text(
                cx,
                top + 360,
                f"{values[j]:.3f}%",
                27,
                MINT if j < 2 else GOLD,
                True,
                "mm",
            )
    text(
        48,
        1091,
        "合成估计取两列噪声的平方和开根号，假设误差独立。图示为绝对差的平方根映射，60% 处饱和。",
        22,
        SOFT,
    )
    text(
        48,
        1132,
        "两景的空间 NRMSE 都高于 6% 门槛。噪声估计不能用于扣减实测误差。",
        22,
        GOLD,
    )
    im.save(dest / "noise.png")


def boundary(dest):
    old, fresh = [read(dest / f) for f in ("previous-boundary.csv", "boundary.csv")]
    assert len(old) == len(fresh) == 36
    assert {r["branch"] for r in old} == {"late-renderer-core"}
    assert {(v["run"], v["check"]) for v in old} == {
        (v["run"], v["check"]) for v in fresh
    }

    def peak(rows, label, size):
        values = [
            float(r["value"])
            for r in rows
            if r["run"] == label and f"_w{size}_" in r["check"]
        ]
        assert len(values) == 3
        return max(values)

    im, draw, text = canvas(1540, 944)
    text(46, 59, "小图降噪的尺寸边界", 43, FG, True)
    text(
        1490,
        61,
        "32 盏灯    /    反照率 0.43    /    每张上限 160 spp",
        23,
        MINT,
        True,
        "rm",
    )
    text(
        48,
        124,
        "每组取 3 个种子、RGB 三通道中最大的绝对均值误差。旧版来自审查线，新版在本机复测。",
        24,
        SOFT,
    )
    text(48, 195, "尺寸", 22, SOFT)
    text(190, 195, "线性误差    %", 22, SOFT)
    for x, title, color in [
        (1010, "旧版降噪", GOLD),
        (1240, "本机原图", SOFT),
        (1465, "本机降噪", MINT),
    ]:
        text(x, 195, title, 23, color, True, "rm")
    for i, w in enumerate(SIZES):
        y = 263 + 91 * i
        draw.rounded_rectangle((30, y - 37, 1508, y + 38), radius=9, fill=PANEL)
        text(48, y, f"{w} × {w}", 22, FG, True)
        cols = (
            peak(old, "boundaryOIDN", w),
            peak(fresh, "boundaryRaw", w),
            peak(fresh, "boundaryOIDN", w),
        )
        for j, (x, v, color) in enumerate(
            zip((1010, 1240, 1465), cols, (GOLD, SOFT, MINT))
        ):
            text(x, y, f"{v:.3f}%", 26, color, True, "rm")
            if j != 1:
                yy = y + (j - 1) * 12
                draw.rounded_rectangle(
                    (190, yy - 8, 190 + v * 282, yy + 8), radius=4, fill=color
                )
    x = 190 + round(1.5 * 282)
    draw.line((x, 228, x, 759), width=2, fill=FG)
    text(x, 195, "上限 1.5%", 21, FG, True, "mm")
    a, b = [
        abs(peak(data, "boundaryOIDN", 63) - peak(data, "boundaryOIDN", 64))
        for data in (old, fresh)
    ]
    text(
        46,
        818,
        f"63 × 63 与 64 × 64 的峰值差距从 {a:.3f} 降至 {b:.3f} 个百分点。",
        29,
        FG,
        True,
    )
    text(
        48,
        888,
        "旧版 018645e    /    本机采用连续权重恢复均匀接收面的均值。原始光照和降噪成片分开验收。",
        22,
        SOFT,
    )
    im.save(dest / "size.png")


def main():
    root, dest = (Path(p) for p in sys.argv[1:])
    (record,) = json.loads((root / "manifest.json").read_text())
    assert (
        record["adapter"] in ("native", "native-r6")
        and record["dark"]
        and record["profiles"] == ["physics", "product"]
    )
    probe = root / record["binary"]
    assert probe.name.endswith(record["revision"][:12])
    r6 = record["adapter"] == "native-r6"
    if r6:
        assert 0 < json.loads((root / "lease.json").read_text())["seconds"] < 600
        dest.mkdir(parents=True, exist_ok=True)
    for group in TABLES:
        if r6 and group == "boundary":
            continue
        src = probe / f"{group}.csv"
        (dest / src.name).write_text(src.read_text())
    (dest / "manifest.json").write_bytes((root / "manifest.json").read_bytes())
    comparison(root, probe, dest)
    noise(root, probe, dest)
    if not r6:
        boundary(dest)
    # Keep the same directory structure for both official --score entry points.
    with zipfile.ZipFile(dest / "evidence.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for src in sorted(root.rglob("*")):
            if (
                src.suffix in (".f32", ".json", ".jsonl", ".csv", ".txt", ".exr")
                and src.is_file()
            ):
                z.write(src, src.relative_to(root))


if __name__ == "__main__":
    main()
