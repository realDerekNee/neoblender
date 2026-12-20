"""Readable paired ledgers and labelled 200% samples, separate from the blind test."""

from metric10 import *
from evidence import font
from PIL import ImageDraw
from assess10 import classify

names = {"phone": "手机", "perfume": "香水", "stage": "舞台"}
words = dict(
    full="整帧",
    frozen="原窗",
    worst="新窗",
    body="瓶身",
    grain="颗粒",
    strip="左侧",
    bias="偏色",
    soft="低频",
    left="窄条",
)


def ledger(dest, rows):
    intro = [
        "# 39 帧逐一核对",
        "",
        "每对数值按 **Neo / Cycles 通过档** 排列，两边都与同一张 2048 参考比较，越小越好。整帧按 RGB 整数平方和判定。原窗沿用第九轮最差位置，新窗按本版重新搜索。两个 208 × 144 窗口都用同一坐标比较。表内保留四位，判定用原值。",
        "",
        "逐帧结论包含瓶身和指定左侧窗的额外条件。两半参考、峰位 F1 和整支片计时见[汇总](proof/tiers.csv)。坐标、样本分配、重建和各阶段秒数在[完整表](proof/matched.csv)。",
        "",
    ]

    def duo(r, k):
        left, right = float(r[k]), float(r["cy_" + k])
        s = f"{left:.4f} / {right:.4f}"
        return "**" + s + "**" if abs(left) > abs(right) else s

    for n, label in names.items():
        group = sorted([r for r in rows if r["scene"] == n], key=key)
        assert len(group) == 13
        intro.extend([f"## {label}", "", "| 帧 | 整帧 | 原窗 | 新窗 | 未过项 |", "|---:|---:|---:|---:|---|"])
        for r in group:
            bad = classify(r)
            assert bad == r["deficits"].split()
            why = "、".join(words[k] for k in bad) or "通过"
            intro.append(f"| {r['frame']} | {duo(r,'full')} | {duo(r,'frozen')} | {duo(r,'worst')} | {why} |")
        intro.append("")
        if n == "perfume":
            intro.extend(
                [
                    "### 平坦瓶身",
                    "",
                    "固定窗左上角 (720,690)，大小 244 × 124。颗粒用亮度残差去除 σ 1.1 像素高斯平滑后的 RMS。最后一列是额外观察的低频残差，取 σ 4 像素。粗体标出超过 Cycles 的数值。",
                    "",
                    "| 帧 | 瓶身 RGB | 颗粒 | 低频观察 |",
                    "|---:|---:|---:|---:|",
                ]
            )
            for r in group:
                intro.append(f"| {r['frame']} | {duo(r,'body')} | {duo(r,'grain')} | {duo(r,'low')} |")
            intro.append("")
        if n == "stage":
            r = group[-1]
            assert int(r["frame"]) == 60
            intro.extend(
                [
                    "### 舞台第 60 帧左侧",
                    "",
                    "左上角 (64,640)。窄条为原窗左上 16 × 72，均值保留方向，以绝对值判定。",
                    "",
                    "| RGB | 亮度偏差 | 低频 | 窄条偏差 | 窄条 RMS 观察 |",
                    "|---:|---:|---:|---:|---:|",
                    "| "
                    + " | ".join(duo(r, k) for k in ["strip", "bias", "soft", "left", "left_rmse"])
                    + " |",
                    "",
                ]
            )
    (dest / "FRAMES.md").write_text("\n".join(intro))


def analysis_panel(dest, rows):
    group = {key(r): r for r in rows}
    boxes = [
        ("phone", 16, 816, 256, "镜头上缘"),
        ("perfume", 56, 1072, 320, "竖线"),
        ("perfume", 6, 714, 680, "平坦瓶身"),
        ("perfume", 31, 830, 480, "细闪与折射"),
        ("stage", 60, 48, 640, "左侧烟带"),
    ]
    w, h = 248, 144
    step = 2 * w + 12
    pitch = 2 * h + 65
    img = Image.new("RGB", (step * 4 + 40, len(boxes) * pitch + 132), "#111319")
    draw = ImageDraw.Draw(img)
    draw.text((26, 17), "体积光与雾   /   第十轮   ·   同位置比较", font=font(31, True), fill="#f3f5fa")
    draw.text(
        (img.width - 27, 28),
        "1080p    ×    200%     /     AgX RGB",
        font=font(18),
        fill="#b6c4d2",
        anchor="ra",
    )
    for j, hdr in enumerate(
        ["第九轮  ·  完整 R7", "第十轮  ·  R7 + R8 及优化", "Cycles 通过档", "Cycles 2048 参考"]
    ):
        draw.text(
            (26 + j * step, 75),
            hdr,
            font=font(22, True),
            fill=["#e2e6ee", "#9be4d5", "#e2e6ee", "#e2e6ee"][j],
        )
    for k, (n, i, x, y, label) in enumerate(boxes):
        p = group[n, i]
        a = load(r9[n, i]["path"], r9[n, i]["file_sha"])
        b = load(p["path"], p["sha256"])
        c = load(cycles[n, i]["path"], p["cycles"])
        t = load(hero(n, i), p["ref"])
        top = 106 + k * pitch
        draw.text((26, top + 6), f"{names[n]}  {i:02d}   /   {label}", font=font(19), fill="#bcc7d6")
        draw.text(
            (img.width - 26, top + 6),
            f"({x}, {y})    {w} × {h} px",
            font=font(18),
            fill="#bcc7d6",
            anchor="ra",
        )
        for j, u in enumerate([a, b, c, t]):
            tile = at(u, x, y, w, h)
            block = Image.fromarray(tile.astype("uint8")).resize((2 * w, 2 * h), Image.Resampling.NEAREST)
            img.paste(block, (26 + j * step, top + 39))
    img.save(dest / "diagnosis-200.png")


if __name__ == "__main__":
    dest = Path(sys.argv[1])
    rows = read(dest / "proof/matched.csv")
    ledger(dest, rows)
    analysis_panel(dest, rows)
