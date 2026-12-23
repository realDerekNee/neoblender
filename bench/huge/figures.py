"""Lay out captured, unretouched full-frame PNGs and nearest-neighbor details."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import uniform_filter
from score import ROOT, put, rgb

LABELS = {
    "night": ("滨水夜城", "32,025 栋建筑  ·  2.32 亿三角形  ·  48 盏街灯"),
    "marble": ("大理石 Lucy", "2,805.6 万三角形  ·  Burley 次表面散射"),
    "groom": ("毛绒角色", "1,000 万根渐细毛发  ·  原始顺序"),
    "bundles": ("毛绒角色", "1,000 万根渐细毛发  ·  按朝向分组"),
    "studio": ("棚拍毛绒角色", "1,000 万根渐细毛发  ·  36 盏灯"),
    "gallery": ("玻璃展柜", "12 张 8K 贴图  ·  42 盏灯  ·  镜面金属"),
}
CENTER = {
    "night": (936, 580),
    "marble": (1017, 445),
    "gallery": (747, 517),
    "groom": (1065, 590),
    "bundles": (1065, 590),
    "studio": (1065, 590),
}
BG = "#10171e"
FG = "#edf4fc"
ACCENT = "#82e3d4"
DIM = "#a9bdcc"


def tile(scene, native, detail=False):
    folder = ROOT / native / scene / "neo"
    data = json.loads((folder / "audit.json").read_text())
    a = Image.open(folder / "n32-17431.png").convert("RGB")
    b = Image.open(ROOT / "r2raw" / scene / "cycles" / "c32-17431.png").convert("RGB")
    if a.size != b.size or a.size != (1920, 1080):
        raise ValueError("unexpected output size")
    if detail:
        x, y = CENTER[scene]

        def zoom(img):
            return img.crop((x - 225, y - 108, x + 225, y + 108)).resize(
                (900, 432), Image.Resampling.NEAREST
            )

        a, b = zoom(a), zoom(b)
    return a, b, data


def panel(folder, selection, detail=False, full=False):
    small = not full
    w, h = (900, 432) if detail else ((1920, 1080) if full else (896, 504))
    g = 28 if small else 44
    row = h + (100 if small else 124)
    top = 100 if small else 132
    sheet = Image.new("RGB", (w * 2 + g * 3, top + len(selection) * row + g), BG)
    d = ImageDraw.Draw(sheet)
    for j, engine in enumerate(["NeoBlender", "Cycles Metal RT"]):
        x = g + j * (w + g)
        put(d, (x, g - 8), engine, 36 if small else 48, ACCENT if j == 0 else FG, True)
        label = (
            "200%  ·  逐像素放大"
            if detail
            else ("100%  ·  1920 × 1080" if full else "1080p  ·  整幅缩览")
        )
        put(
            d,
            (x, g + (40 if small else 54)),
            label + "   /   32 spp   /   AgX   /   未降噪",
            19 if small else 27,
            DIM,
        )
    for i, (scene, tag) in enumerate(selection.items()):
        y = top + row * i
        a, b, data = tile(scene, tag, detail)
        c, n = data["timing"]
        label, scale = LABELS[scene]
        d.line((g, y, sheet.width - g, y), fill="#32434e", width=2)
        put(d, (g, y + 14), label, 25 if small else 36, FG, True)
        put(d, (g, y + (53 if small else 70)), scale, 19 if small else 28, DIM)
        for j, (im, t) in enumerate([(a, n), (b, c)]):
            x = g + j * (w + g)
            put(
                d,
                (x + (515 if small else 1260), y + 16),
                f"首帧   {t['first']:,.1f} ms",
                22 if small else 34,
                FG,
            )
            put(
                d,
                (x + (515 if small else 1260), y + (53 if small else 70)),
                f"热帧   {t['steady']:,.1f} ms",
                19 if small else 28,
                DIM,
            )
            if j:
                put(d, (x, y + 14), "本图用种子 17431", 22 if small else 32, FG)
                put(
                    d,
                    (x, y + (53 if small else 70)),
                    "三个种子的热帧中位数",
                    19 if small else 28,
                    DIM,
                )
            sheet.paste(im.resize((w, h), Image.Resampling.LANCZOS), (x, y + row - h))
    name = next(iter(selection)) if full else "detail" if detail else "comparison"
    sheet.save(folder / f"{name}.png")


def fur(folder, tag, scene):
    old = ROOT / "r2old" / "hair" / "neo" / "n32-17431.png"
    ref0 = ROOT / "r2ref" / "hair" / "cycles" / "c512.png"
    ref1 = ROOT / "r2ref" / scene / "cycles" / "c512.png"
    if not old.exists() or not ref0.exists():
        return  # The legacy control is optional on a fresh checkout.
    paths = [
        old,
        ROOT / tag / scene / "neo" / "n32-17431.png",
        ROOT / "r2raw" / scene / "cycles" / "c32-17431.png",
    ]
    labels = [
        "旧版滤波  ·  仅两条间接路径",
        "Neo  ·  完整 32 样本",
        "Cycles  ·  完整 32 样本",
    ]
    w, _h, g = 653, 422, 24
    sheet = Image.new("RGB", (3 * w + 4 * g, 1140), BG)
    d = ImageDraw.Draw(sheet)
    put(d, (g, 18), "脸部阴影与毛尖", 34, FG, True)
    put(
        d,
        (g, 72),
        "上排为原图局部，下排为 9 × 9 窗内的有符号残差。灰色为零，亮处偏亮，暗处偏暗。",
        21,
        DIM,
    )
    box = (630, 352, 1283, 774)
    for j, f in enumerate(paths):
        x = g + j * (w + g)
        put(d, (x, 126), labels[j], 25, ACCENT if j == 1 else FG, True)
        im = Image.open(f).convert("RGB").crop(box)
        sheet.paste(im, (x, 178))
        residual = (
            uniform_filter(
                (rgb(f) - rgb(ref0 if j == 0 else ref1))[352:774, 630:1283], (9, 9, 1)
            )
            * 255
        )
        val = np.sqrt(np.mean(residual**2))
        put(d, (x, 615), f"低频 RGB 误差   {val:.2f} 灰阶", 22, FG)
        grey = np.clip(128 + 20 * residual.mean(2), 0, 255).astype("u1")
        sheet.paste(Image.fromarray(grey).convert("RGB"), (x, 665))
    put(
        d,
        (g, 1097),
        "种子 17431  /  误差显示放大 20 倍  /  旧版与新版分别对照相同近裁剪面的 Cycles 512 参考。",
        20,
        DIM,
    )
    sheet.save(folder / "hair-residual.png")


def lights(folder, runs):
    """Show flagged high-sample pixels in context, without changing the gate."""
    from audit import halves, isolated

    w, h, pad = 810, 378, 32
    sheet = Image.new("RGB", (2 * w + 3 * pad, 1192), BG)
    d = ImageDraw.Draw(sheet)
    put(d, (pad, 20), "孤立亮点复核   /   场景线性 RGB", 35, FG, True)
    put(
        d,
        (pad, 76),
        "两边各取两组 256 样本在线性空间平均，按相同规则独立标记。橙框指向同一像素，原图放大 600%。",
        22,
        DIM,
    )
    for k, scene in enumerate(["night", "gallery"]):
        y = 130 + k * 514
        n = ROOT / runs[scene] / scene / "neo"
        c = ROOT / "r2ref" / scene / "cycles"
        arrays = [sum(halves(f, e, "rgb")) / 2 for f, e in [(n, "n"), (c, "c")]]
        masks = [isolated(x) for x in arrays]
        points = np.argwhere(masks[0] & masks[1])
        if not len(points):
            return
        v, u = points[np.sum((points - [540, 960]) ** 2, axis=1).argmin()]
        left, top = (
            int(np.clip(u - 67, 0, 1920 - 135)),
            int(np.clip(v - 31, 0, 1080 - 63)),
        )
        put(
            d,
            (pad, y),
            f"{LABELS[scene][0]}    同一位置触发 {len(points):,} 个    /    距中心最近的一处 ({u}, {v})",
            26,
            FG,
            True,
        )
        for j, (f, e) in enumerate([(n, "n"), (c, "c")]):
            x = pad + (w + pad) * j
            label = "Cycles" if j else "NeoBlender"
            put(
                d,
                (x, y + 49),
                f"{label}   /   全图 {masks[j].sum():,} 个   /   选中点 RGB 均值 {arrays[j][v, u].mean():.4f}",
                22,
                ACCENT if not j else DIM,
            )
            im = (
                Image.open(f / (e + "512.png"))
                .convert("RGB")
                .crop((left, top, left + 135, top + 63))
            )
            sheet.paste(im.resize((w, h), Image.Resampling.NEAREST), (x, y + 96))
            sx, sy = int(x + (u - left) * 6 + 3), int(y + 96 + (v - top) * 6 + 3)
            d.rectangle(
                (sx - 10, sy - 10, sx + 10, sy + 10), outline="#ff895a", width=2
            )
    put(
        d,
        (pad, 1150),
        "同位置复现支持画面中有真实高亮。所有触发点都保留在零亮点检查内。",
        20,
        DIM,
    )
    sheet.save(folder / "isolated.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("items", nargs="+", help="scene=tag")
    p.add_argument("--primary", default="groom")
    args = p.parse_args()
    args.folder.mkdir(exist_ok=True, parents=True)
    runs = dict(x.split("=") for x in args.items)
    main = {s: runs[s] for s in ("night", "marble", args.primary, "gallery")}
    for detailed in [False, True]:
        panel(args.folder, main, detailed)
    for scene, tag in runs.items():
        panel(args.folder, {scene: tag}, full=True)
    fur(args.folder, runs[args.primary], args.primary)
    lights(args.folder, runs)
