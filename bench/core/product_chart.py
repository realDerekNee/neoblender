"""Make a chart directly from the timed runs. No interpolation of pass/fail boundaries."""

import json
import sys

from PIL import Image, ImageDraw, ImageFont
from product_score import controls, require_historical, root, rows_of

stage = sys.argv[2]
require_historical(stage)
d = root / stage
scores = list(rows_of(d / "budget.csv"))
assert [r["scene"] for r in scores] == ["phone_dark", "perfume_glass", "speaker_light"]
canvas = Image.new("RGB", (1536, 1120), "#101820")
paint = ImageDraw.Draw(canvas)
white = "#eff5f9"
dim = "#a6bacb"
mint = "#65ebcd"
gold = "#ffd490"
blue = "#78a9de"


def label(x, y, content, size=22, color=white, bold=False, anchor="lm"):
    font = ImageFont.truetype("/System/Library/Fonts/Hiragino Sans GB.ttc", size, index=int(bold))
    paint.text((x, y), content, fill=color, font=font, anchor=anchor)


mode = "统一设置    12 → 144 spp" if stage in ("round19", "round21") else "按场景设置采样预算"
if (d / "recipe.json").exists():
    recipe = json.loads((d / "recipe.json").read_text())
    mode = (
        "统一设置    "
        + " → ".join(str(recipe[k]) for k in ("dim", "surround", "pilot", "mid", "cap") if recipe.get(k))
        + " spp"
    )
    if recipe.get("stable") == 3 or recipe.get("opaque_mid"):
        mode = f"中段判断    不透明 {recipe.get('opaque_mid', recipe['mid'])} spp    /    透射 {recipe['mid']} spp    /    上限 {recipe['cap']} spp"
strict = int(stage[5:]) >= 33
label(48, 55, "单帧渲染  /  计时 Cycles 档验收" if strict else "历史单帧渲染", 37, white, True)
label(1488, 56, mode, 26, mint, True, "rm")
label(
    48,
    115,
    "M4 PRO    /    METAL    /    1280 × 720    /    热渲染中位数    /    毫秒，越短越好",
    22,
    dim,
)
for index, (r, subject) in enumerate(zip(scores, ("手机", "香水", "音箱"))):
    y = 161 + index * 284
    paint.rounded_rectangle((32, y, 1504, y + 265), radius=13, fill="#192633")
    label(55, y + 50, subject, 34, white, True)
    passed = int(r["passed"]) == int(r["trials"])
    label(
        55,
        y + 104,
        f"{r['passed']} / {r['trials']}  达标",
        23,
        mint if passed else gold,
    )
    if passed:
        label(
            55,
            y + 176,
            f"原路径  {float(r['classic_ms']) / float(r['median_total_ms']):.2f}×"
            if r["vs_classic"] else "原路径未追平",
            22,
            dim,
        )
        label(
            55,
            y + 217,
            f"Cycles  {float(r['cycles_ms']) / float(r['median_total_ms']):.2f}×",
            22,
            dim,
        )
    times = [float(r[k]) for k in ("median_total_ms", "classic_ms", "cycles_ms")]
    tick = 1040 / max(times)
    x = 332
    for j, (name, color, value) in enumerate(
        zip(("新内核", "原路径", "Cycles"), (mint, blue, "#9faabe"), times)
    ):
        cy = y + 44 + 62 * j
        label(x - 24, cy, name, 23, white, False, "rm")
        end = x + round(value * tick)
        paint.rounded_rectangle((x, cy - 13, end, cy + 13), radius=4, fill=color)
        label(end + 16, cy, f"{value:.1f}", 24, white, True)
    target = float(r["both_10x_ms"])
    pos = x + round(tick * target)
    paint.line((pos, y + 20, pos, y + 211), fill=gold, width=3)
    paint.polygon(((pos - 6, y + 219), (pos, y + 209), (pos + 6, y + 219)), fill=gold)
    label(pos + 17, y + 225, f"10× 目标    {target:.1f} ms", 20, gold)
    label(
        1464,
        y + 225,
        f"追踪 {float(r['median_trace_ms']):.1f} ms      降噪 {float(r['median_denoise_ms']):.1f} ms",
        20,
        dim,
        False,
        "rm",
    )

label(
    48,
    1044,
    f"各场景横轴独立。黄色线取两组对照中更快一方的 1/10。对照为第 {int(controls.name[5:])} 轮复测，新内核用三个种子。",
    20,
    dim,
)
label(
    48,
    1081,
    "各对自身 8192 spp 图。三项均追平计时 Cycles 档才计加速比。原路径一栏还要追平计时原路径档。"
    if strict else "历史口径。全图 PSNR、SSIM 和细节区 PSNR 达到原路径 128 spp。",
    20,
    dim,
)
canvas.save(d / "timing.png")
