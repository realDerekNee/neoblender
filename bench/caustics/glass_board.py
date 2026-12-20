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
from score import csvfile
from sheets import area

names = {"psnr": "整图", "edge": "边缘", "ssim": "SSIM", "subject": "主体", "receiver": "反射或焦散"}


def load_rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def highest(checks):
    return max(
        (r for r in checks if r["ratio_if_qualified"] != ""),
        key=lambda r: int(r["cycles_cap"]),
        default=None,
    )


def group(name, hd, matched=False):
    w = 1920 if hd else size(name)[0]
    parent = base / str(w) / name
    if not (parent / "quality.csv").exists():
        return
    choice = "followup" if name == "ring" else "registered"
    file = parent / "qualification.csv"
    checks = [r for r in load_rows(file) if r["role"] == choice] if file.exists() else []
    frames = load_rows(parent / "quality.csv")
    if matched:
        goal = highest(checks)
    else:
        goal = next((r for r in checks if int(r["cycles_cap"]) == 8192), None)
    if matched and not goal:
        return
    limit = goal["cycles_cap"] if goal else "8192"
    pairs = {r["role"]: r for r in frames if r["cap"] == limit or r["role"] != "cycles"}
    if choice not in pairs:
        return
    trial = pairs[choice]
    if goal:
        assert "cycles" in pairs and goal["tag"] == trial["tag"]
    else:
        assert "cycles" not in pairs
        goal = {"w": str(w), "tag": trial["tag"], "neo_ms": trial["first_ms"], "neo_psnr": trial["psnr"]}
    return goal, checks, [pairs.get(k, {}) for k in ("cycles", "original-" + choice, choice)]


def panel(hd, matched=False, alternate=False):
    ready = [(n, *v) for n in configs if (v := group(n, hd, matched))]
    if not ready:
        return
    tw, th = (472, 228) if hd else (334, 176)
    boxw = 4 * tw + 3 * 12 + 64
    barheight = th + 142
    page, draw = sheet(boxw, 205 + barheight * len(ready) + 91)
    top = "1920 × 1080" if hd else "原分辨率"
    title = "各场景五项全过的最高实测上限" if matched else "与 Cycles 自适应 8192 上限的对照"
    text(draw, (32, 18), f"{top}     /     {title}", 29, bold=True)
    text(
        draw,
        (33, 76),
        "参考种子 117，有效测试帧用种子 42     ·     原像素局部     ·     时间为整帧首张，含所选降噪",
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
        if alternate:
            zone = 1 - zone
        region = regions(name, w)[zone]
        cx, cy = (region[0] + region[2]) // 2, (region[1] + region[3]) // 2
        u = max(0, min(w - tw, cx - tw // 2))
        v = max(0, min(w * 9 // 16 - th, cy - th // 2))
        legend = label[name] + "    /    " + area[name][zone]
        if matched:
            legend += f"      ·      Cycles 自适应上限 {full['cycles_cap']} spp"
            if full["cycles_ms"] != full["fastest_eligible_ms"]:
                legend += f"      ·      过线最快对照 {float(full['fastest_eligible_ms']) / 1000:.3f} s"
        text(draw, (32, y), legend, 19, ink, True)
        for j, f in enumerate([None] + frames):
            x = 32 + (tw + 12) * j
            if j and not f:
                draw.rectangle((x, y + 35, x + tw - 1, y + th + 34), fill="#1b2534")
                text(draw, (x + tw // 2 - 61, y + th // 2 + 20), "缺少有效帧", 20, muted)
                continue
            im = openpng(out / (f["png"] if f else frames[-1]["ref"]))
            page.paste(im.crop((u, v, u + tw, v + th)), (x, y + 35))
            caption = (
                f"{float(f['first_ms']) / 1000:.3f} s    ·    {float(f['psnr']):.2f} dB"
                if f
                else f"{w} × {w * 9 // 16}"
            )
            text(draw, (x, y + th + 44), caption, 17, (muted, gold, muted, teal)[j])
        if not frames[0]:
            text(
                draw,
                (32, y + th + 85),
                "没有有效的 Cycles 自适应 8192 对照，保留独立固定参考和实际首帧数据。",
                16,
                muted,
            )
            continue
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
        + (
            "钻戒的 Cycles 自适应使用 768 像素分块。缺失帧不计分、计时。"
            if hd
            else "香水为 1280 × 720，另三场为 640 × 360。"
        ),
        16,
        muted,
    )
    prefix = "matched" if matched else "quality"
    if alternate:
        prefix += "-second"
    page.save(base / (prefix + ("-hd.png" if hd else "-native.png")))


def records():
    rows = []
    for hd in (False, True):
        for n in configs:
            pair = group(n, hd)
            if not pair:
                continue
            target, checks, (_, original, _) = pair
            best = highest(checks) or {}
            main = next((q for q in checks if q["cycles_cap"] == "8192"), {})
            row = {
                "scene": n,
                "w": target["w"],
                "tag": target["tag"],
                "neo_ms": target["neo_ms"],
                "original_ms": original.get("first_ms", ""),
                "neo_psnr": target["neo_psnr"],
                "cycles8192_psnr": main.get("cycles_psnr", ""),
                "cycles8192_misses": main.get("misses", "unmeasured"),
                "cycles8192_qualified_ratio": main.get("ratio_if_qualified", ""),
                "measured_caps": " ".join(c["cycles_cap"] for c in checks),
                "highest_passed_cap": best.get("cycles_cap", ""),
                "matched_cycles_psnr": best.get("cycles_psnr", ""),
                "matched_cycles_ms": best.get("fastest_eligible_ms", ""),
                "matched_ratio": best.get("ratio_if_qualified", ""),
            }
            rows.append(row)
    csvfile(base / "matched.csv", rows)


if __name__ == "__main__":
    records()
    for hd in (False, True):
        panel(hd)
        panel(hd, True)
        panel(hd, alternate=True)
        panel(hd, True, alternate=True)
