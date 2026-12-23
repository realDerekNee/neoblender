"""One-page, locally reproducible comparison of the product work, rounds 22 through 32."""

import csv
import json
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import pymupdf
from pypdf import PdfReader
from reportlab import rl_config
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

root = Path(sys.argv[1]).resolve()
out = root / "round32"
images = json.loads((root.parent / "round1/eq5/results.json").read_text())
subjects = ("phone_dark", "perfume_glass", "speaker_light")
names = ("手机", "香水", "音箱")
rounds = [
    "固定材质分量索引",
    "仅细节区全宽降噪",
    "提前终止对照",
    "增加二次判断",
    "统一参数复核",
    "保护玻璃暗倒影",
    "自动选择外侧步幅",
    "亮暗区 4 spp 早停",
    "亮暗区 8 spp 早停",
    "玻璃保护提前",
    "合并两项保护",
]


def rows(i, file):
    with (root / f"round{i}" / file).open() as f:
        return list(csv.DictReader(f))


def collect():
    result = []
    for idx, strategy in enumerate(rounds, 22):
        repeated = idx in (26, 29, 30, 31, 32)
        control = rows(26 if idx >= 26 else 13, "controls.csv")
        data = rows(idx, "budget.csv" if repeated else "speed.csv")
        for name in subjects:
            group = [r for r in data if r["scene"] == name]
            times = {r["engine"]: float(r["ms"]) for r in control if r["scene"] == name}
            if repeated:
                (choice,) = group
                ok = choice["passed"] == choice["trials"] == "3"
                ms = float(choice["median_total_ms"])
                passed = int(choice["passed"])
            else:
                (choice,) = (r for r in group if r["engine"] == "prototype")
                ok = choice["passed"] == "True"
                ms = float(choice["ms"])
                passed = int(ok)
            sample = rows(idx, "shared.csv") if repeated else [choice]
            sample = [v for v in sample if v["scene"] == name]
            def equivalent(engine, control=control, name=name, sample=sample):
                (target,) = [r for r in control if r["scene"] == name and r["engine"] == engine]
                return sum(all(float(v[k]) >= float(target[k]) for k in ("psnr", "ssim", "edge_db")) for v in sample)

            entry = {
                "legacy_passed": passed,
                "classic_passed": equivalent("classic"),
                "round": idx,
                "experiment": strategy,
                "scene": name,
                "seeds": 3 if repeated else 1,
                "passed": equivalent("cycles"),
                "ms": ms,
                "classic_ms": times["classic"],
                "cycles_ms": times["cycles"],
            }
            for key in ("classic", "cycles"):
                ratio = times[key] / ms
                metric = "vs_" + key
                assert (not choice[metric]) if not ok else abs(ratio - float(choice[metric])) < 0.00051
                allow = entry["passed"] == len(sample) and (key == "cycles" or entry["classic_passed"] == len(sample))
                entry[metric] = round(ratio, 5) if allow else ""
            result.append(entry)
    with (out / "rounds22-32.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=result[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(result)
    return result


def sources(scene):
    old = root / "round26"
    ref = images[scene]
    return [
        json.loads((old / (scene + "_control.jsonl")).read_text())["png"],
        json.loads((out / (scene + "_shared365.jsonl")).read_text())["png"],
        ref["nbref"]["png"],
        json.loads((old / "cycles_check" / (scene + ".json")).read_text())["png"],
        ref["ref"]["png"],
    ]


records = collect()
font_dir = Path("/System/Library/Fonts")
for tag, path, sub in [
    ("CN", "STHeiti Light.ttc", 1),
    ("CB", "STHeiti Medium.ttc", 1),
    ("N", "Supplemental/Arial.ttf", 0),
    ("B", "Supplemental/Arial Bold.ttf", 0),
]:
    pdfmetrics.registerFont(TTFont(tag, str(font_dir / path), subfontIndex=sub))
w, h = 1080, 1480
pdf = out / "rounds22-32.pdf"
rl_config.useA85 = 0
page = Canvas(str(pdf), pagesize=(w, h), pageCompression=1, invariant=1)
page.setTitle("NeoBlender 单帧渲染对照 | 22-32")
page.setAuthor("NeoBlender")
ink, muted, teal = "#122739", "#455F6D", "#006C60"
navy, mint, white = "#102532", "#74ECCE", "#FFFFFF"
rule, light, pale = "#D4DEDF", "#F0F5F5", "#D9F5EC"


def box(x, y, width, height, color):
    page.setFillColor(HexColor(color))
    page.rect(x, h - y - height, width, height, fill=1, stroke=0)


def text(x, y, content, size=14, font="CN", color=ink, align="left", maxwidth=None):
    content = str(content)
    width = pdfmetrics.stringWidth(content, font, size)
    if maxwidth is not None:
        assert width <= maxwidth, (content, width, maxwidth)
    x -= {"left": 0, "center": width / 2, "right": width}[align]
    assert 0 <= x and x + width <= w, (x, width, content)
    page.setFillColor(HexColor(color))
    page.setFont(font, size)
    page.drawString(x, h - y, content)


def frame(path, x, y, width):
    height = width * 720 / 896
    offset = width * 192 / 896
    page.saveState()
    rect = page.beginPath()
    rect.rect(x, h - y - height, width, height)
    page.clipPath(rect, stroke=0, fill=0)
    page.drawImage(str(path), x - offset, h - y - height, width=width + 2 * offset, height=height)
    page.restoreState()


box(0, 0, w, h, white)
box(0, 0, w, 141, navy)
box(38, 23, 22, 4, mint)
text(72, 31, "NEOBLENDER     /     METAL     /     22 - 32", 15, "B", mint)
text(1042, 31, "M4 PRO      1280 × 720      2026.12.19", 14, "B", white, "right")
text(36, 84, "单帧渲染画质复核", 40, "CB", white)
text(1042, 80, "第 32 轮  ·  追平计时 Cycles 档  3 / 9", 20, "CB", mint, "right")
text(
    38,
    119,
    "音箱三个种子均追平 Cycles，快 3.91 倍。手机和香水没有追平，原先手机的 10.60 倍不计入同画质成绩。",
    18,
    "CN",
    white,
)
text(38, 177, "第 32 轮成片", 23, "CB")
text(
    1042, 176, "新内核取种子 365，均展示中央 896 × 720 区域。耗时取三种子的中位数。", 14, "CN", muted, "right"
)
left, step, span = 165, 177, 169
colnames = ["原路径", "新内核  ·  160 spp", "NeoBlender 参考", "Cycles Metal", "Cycles 参考"]
for i, key in enumerate(colnames):
    x = left + step * i
    box(x, 194, span, 30, teal if i == 1 else light)
    text(x + span / 2, 214, key, 15, "CB", white if i == 1 else ink, "center")
for i, (scene, row) in enumerate(zip(subjects, records[-3:])):
    top = 228 + i * 145
    text(38, top + 29, names[i], 21, "CB")
    text(38, top + 60, f"{row['ms']:.1f} ms", 20, "B", teal)
    text(38, top + 90, f"过线  {row['passed']} / 3", 14, "CN", muted)
    value = f"Cycles  {row['vs_cycles']:.2f}×" if row["vs_cycles"] else "未达标"
    text(38, top + 113, value, 14, "CB", teal if row["vs_cycles"] else "#9C4418")
    for j, src in enumerate(sources(scene)):
        frame(src, left + j * step, top, span)
    if i < 2:
        box(38, top + 140, 112, 1, rule)
text(38, 685, "实测时间与达标倍数", 22, "CB")
text(
    1042,
    684,
    "时间为毫秒。浅绿色为三种子，白色为单种子。未达标处只保留时间。",
    14,
    "CN",
    muted,
    "right",
    751,
)
box(38, 701, 1004, 56, navy)
text(50, 735, "轮次", 14, "CB", white)
text(101, 735, "本轮变化", 14, "CB", white)
start, pitch = 247, 265
for i in range(3):
    x = start + i * pitch
    text(x + pitch / 2, 722, names[i], 16, "CB", white, "center")
    for dx, sub in zip([64, 156, 247], ["耗时", "对原路径", "对 Cycles"]):
        text(x + dx, 746, sub, 13, "CB", mint, "right")
for i, experiment in enumerate(rounds):
    top = 757 + 32 * i
    row = records[3 * i : 3 * i + 3]
    is_multi = row[0]["seeds"] == 3
    box(38, top, 1004, 32, (pale if i == 10 else "#EEF9F5") if is_multi else white)
    box(38, top + 31, 1004, 0.7, rule)
    text(57, top + 21, i + 22, 15, "B", teal if is_multi else muted)
    text(101, top + 21, experiment, 14, "CB" if i == 10 else "CN", maxwidth=146)
    for j, value in enumerate(row):
        x = start + j * pitch
        text(x + 64, top + 21, f"{value['ms']:.1f}", 15, "B" if i == 10 else "N", ink, "right")
        for dx, k in [(156, "vs_classic"), (247, "vs_cycles")]:
            v = value[k]
            if not v:
                text(x + dx, top + 21, "未达标", 13, "CB", "#9C4418", "right")
                continue
            text(
                x + dx,
                top + 21,
                f"{v:.2f}×",
                15,
                "B" if i == 10 or v >= 10 else "N",
                teal if v >= 10 or i == 10 else ink,
                "right",
            )
for x in (start, start + pitch, start + pitch * 2):
    box(x, 709, 0.8, 40, "#385363")
    box(x, 757, 0.65, 351, rule)
text(38, 1145, "第 32 轮时间分布与目标", 21, "CB")
text(1042, 1145, "10 倍目标取两组对照中较快一方耗时的十分之一。", 14, "CN", muted, "right")
box(38, 1161, 1004, 127, light)
for x, k in zip([255, 398, 544, 680, 849, 1018], ["原路径", "Cycles", "追踪", "降噪", "整帧", "10 倍目标"]):
    text(x, 1184, k, 14, "CB", muted, "right")
text(53, 1184, "毫秒", 14, "CB", muted)
for i, b in enumerate(rows(32, "budget.csv")):
    top = 1213 + i * 29
    text(53, top, names[i], 15, "CB")
    for x, k in zip(
        [255, 398, 544, 680, 849, 1018],
        ["classic_ms", "cycles_ms", "median_trace_ms", "median_denoise_ms", "median_total_ms", "both_10x_ms"],
    ):
        value = Decimal(b[k]).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        text(x, top, str(value), 15, "B" if x >= 849 else "N", teal if x == 1018 else ink, "right")
text(38, 1321, "如何读这些数字", 18, "CB")
for i, s in enumerate(
    [
        "各对自身 8192 spp 参考图。整图 PSNR、SSIM 和细节 PSNR 须追平计时 Cycles 档。对原路径还须追平计时原路径档。",
        "每组独立渲染四次，去掉首帧取中位数，含降噪，不含启动、场景求值和写图。三种子组须全过，追踪和降噪分别取中位数。",
        "22 至 25 轮使用第 13 轮同机对照。第 26 轮起重新测量原路径和 Blender 5.3 Cycles Metal，参数保持一致。第 30 轮弃样一次后补测。",
        "复核保留旧表已选配置，未重选或插值。各自参考图不同，指标追平不代表物理等价。单种子筛选不代表通用性能。",
    ]
):
    text(38, 1351 + 23 * i, s, 14, "CN", muted, maxwidth=1004)
box(38, 1442, 1004, 1, rule)
text(38, 1465, "NEOBLENDER   /   RENDERER CORE", 12, "B", muted)
text(1042, 1465, "22 - 32      /      01", 12, "B", muted, "right")
page.showPage()
page.save()
doc = PdfReader(str(pdf))
assert len(doc.pages) == 1
for token in ("单帧渲染画质复核", "音箱", "未达标", "245.04", "8192", "Cycles"):
    assert token in doc.pages[0].extract_text(), token
with pymupdf.open(str(pdf)) as check:
    assert len(check[0].get_images()) == 15
    check[0].get_pixmap(matrix=pymupdf.Matrix(2, 2), alpha=False).save(str(pdf.with_suffix(".png")))
    check[0].get_pixmap(matrix=pymupdf.Matrix(0.9, 0.9), alpha=False).save("target/single/sheet-check.png")
print("One page, 15 measured images, 33 comparisons")
