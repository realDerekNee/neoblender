"""Native-pixel comparisons with actual eligible numbers kept separate from the full target."""

import csv

from glass_equal import criteria
from glass_report import (
    base,
    configs,
    gold,
    ink,
    label,
    muted,
    openpng,
    out,
    regions,
    sheet,
    size,
    teal,
    text,
)
from sheets import area

names = {"psnr": "整图", "edge": "边缘", "ssim": "SSIM", "subject": "主体", "receiver": "反射或焦散"}


def load_rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def group(name, hd):
    w = 1920 if hd else size(name)[0]
    parent = base / str(w) / name
    if not (parent / "qualification.csv").exists():
        return
    choice = "followup" if name == "ring" else "registered"
    checks = [r for r in load_rows(parent / "qualification.csv") if r["role"] == choice]
    frames = load_rows(parent / "quality.csv")
    pairs = {r["role"]: r for r in frames if r["cap"] == "8192" or r["role"] != "cycles"}
    full = next((r for r in checks if int(r["cycles_cap"]) == 8192), None)
    if not full or ("original-" + choice) not in pairs:
        return
    return full, checks, [pairs[k] for k in ("cycles", "original-" + choice, choice)]


def panel(hd):
    ready = [(n, *v) for n in configs if (v := group(n, hd))]
    if not ready:
        return
    tw, th = (472, 228) if hd else (334, 176)
    boxw = 4 * tw + 3 * 12 + 64
    barheight = th + 142
    page, draw = sheet(boxw, 205 + barheight * len(ready) + 91)
    top = "1920 × 1080" if hd else "原分辨率"
    text(draw, (32, 18), f"{top}     /     与 Cycles 自适应 8192 上限的对照", 29, bold=True)
    text(
        draw,
        (33, 76),
        "参考种子 117，三张测试帧均为种子 42     ·     原像素局部     ·     时间为整帧首张，含所选降噪",
        18,
        muted,
    )
    for j, (heading, detail) in enumerate(
        (
            ("Cycles 固定", "8192 spp，无降噪"),
            ("Cycles 自适应", "阈值 0.010，开启降噪"),
            ("原路径", "上限 3072 spp"),
            ("候选", "上限 3072 spp"),
        )
    ):
        x = 32 + (tw + 12) * j
        text(draw, (x, 128), heading, 20, (ink, gold, muted, teal)[j], True)
        text(draw, (x, 161), detail, 16, muted)
    for i, (name, full, checks, frames) in enumerate(ready):
        y = 205 + i * barheight
        w = int(full["w"])
        # Show the material surface under discussion, not a heatmap-guided crop.
        zone = int(name in ("perfume_glass", "ring"))
        region = regions(name, w)[zone]
        cx, cy = (region[0] + region[2]) // 2, (region[1] + region[3]) // 2
        u = max(0, min(w - tw, cx - tw // 2))
        v = max(0, min(w * 9 // 16 - th, cy - th // 2))
        text(draw, (32, y), label[name] + "    /    " + area[name][zone], 19, ink, True)
        for j, f in enumerate([None] + frames):
            x = 32 + (tw + 12) * j
            im = openpng(out / (f["png"] if f else frames[0]["ref"]))
            page.paste(im.crop((u, v, u + tw, v + th)), (x, y + 35))
            caption = (
                f"{float(f['first_ms']) / 1000:.3f} s    ·    {float(f['psnr']):.2f} dB"
                if f
                else f"{w} × {w * 9 // 16}"
            )
            text(draw, (x, y + th + 44), caption, 17, (muted, gold, muted, teal)[j])
        misses = full["misses"].split()
        vals = []
        for k in criteria:
            key = names[k] if k not in ("subject", "receiver") else area[name][int(k == "receiver")]
            value = float(full["delta_" + k])
            vals.append(f"{key}  {value:+.6f}" if k == "ssim" else f"{key}  {value:+.3f}")
        text(draw, (32, y + th + 85), "候选减自适应    ·    " + "       ".join(vals), 16, muted)
        result = (
            f"通过   {full['ratio_if_qualified']}×"
            if not misses
            else f"{len(criteria) - len(misses)} / 5    未过线"
        )
        text(draw, (boxw - 235, y + th + 84), result, 17, teal if not misses else gold, True)
    y = 205 + len(ready) * barheight
    draw.line((32, y - 10, boxw - 32, y - 10), fill="#405165")
    text(
        draw,
        (32, y + 9),
        "五项均须不低于对照。除 SSIM 外，数值为相对固定参考的 PSNR，单位 dB。负值表示候选落后。",
        16,
        muted,
    )
    text(
        draw,
        (32, y + 42),
        "钻戒列出后测的 0.006 档，其余沿用原定采样档。"
        + ("钻戒 Cycles 自适应使用 768 像素分块。" if hd else "香水为 1280 × 720，另三场为 640 × 360。"),
        16,
        muted,
    )
    page.save(base / ("quality-hd.png" if hd else "quality-native.png"))


if __name__ == "__main__":
    panel(False)
    panel(True)
