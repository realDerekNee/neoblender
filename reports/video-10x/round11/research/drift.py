"""Draw a data table of continuous-film accuracy drift. No recomputed images or resampling."""

from reel_positive import here, p, v
from PIL import Image, ImageDraw
from statistics import mean

names = (
    ("pendant", "铜色灯具"),
    ("tea", "移动茶杯"),
    ("quay", "街景横移"),
    ("flacon", "金属瓶"),
    ("ship", "飞船"),
)
starts = [16, 30, 59, 76, 103, 134, 146, 187, 201, 229]
extra = {30, 76, 134, 201}
out = Image.new("RGB", (1792, 932), v.ink)
d = ImageDraw.Draw(out)


def text(x, y, s, size=25, color=v.white, **kw):
    v.label(d, (x, y), s, size, color, **kw)


def cells(values, x, y, w, limit, decimals):
    for j, val in enumerate(values):
        pos = x + j * w
        color = "#163d3a" if val >= limit else "#502d30"
        fg = v.teal if val >= limit else v.rose
        d.rounded_rectangle((pos, y - 25, pos + w - 6, y + 25), 6, color)
        text(pos + w - 17, y, f"{val:+.{decimals}f}", 22, fg, right=True, mono=True, bold=True)


def table(k):
    key = k + "-proposal" if (p / (k + "-proposal.mp4")).exists() else k
    f = v.table(p / (key + "-frames.csv"))
    frames = {int(z["frame"]) for z in f}
    assert len(f) == 40 and frames == {t + i for t in starts for i in (0, 1)}

    def changes(n, field):
        old, new = [float(item[field]) for item in f if int(item["frame"]) == n]
        return new - old

    vals = [mean([changes(n, "psnr"), changes(n + 1, "psnr")]) for n in starts]
    half = [mean(vals[:5]), mean(vals[5:])]
    gate = [changes(n, "roi") for n in (16, 103, 229)]
    return vals, half, gate


def build():
    text(48, 48, "NEOBLENDER    /    11      /      240 FRAMES", 23, v.teal, mono=True, bold=True)
    text(1744, 48, "候选相对 64 spp   /   两版分别与 256 spp 参考帧比较", 23, v.muted, right=True)
    text(48, 114, "复用画质沿镜头的变化", 44, v.white, bold=True)
    text(1744, 115, "上三行首轮被拦截     ·     下两行预检放行", 23, v.muted, right=True)
    d.line((48, 162, 1744, 162), "#334857", 2)
    text(48, 206, "全幅 PSNR 差值   /   dB", 28, v.white, bold=True)
    text(1744, 206, "每格是标注帧与下一帧的平均值。主组与追加组分别按组均值验收。", 22, v.muted, right=True)
    for j, n in enumerate(starts):
        text(342 + 119 * j, 258, f"F{n:03}", 21, v.gold if n in extra else v.white, mono=True, right=True)
    for j, s in enumerate(("前半", "后半")):
        text(1623 + j * 119, 258, s, 21, v.muted, right=True)
    for i, (k, title) in enumerate(names):
        y = 306 + i * 58 + int(i >= 3) * 20
        if i == 3:
            d.line((48, y - 40, 1744, y - 40), "#334857", 2)
        text(48, y, title, 24)
        vals, half, gate = table(k)
        cells(vals, 240, y, 119, -0.3, 2)
        cells(half, 1521, y, 119, -0.3, 2)
    text(48, 633, "青色代表不低于 -0.30 dB，红色低于此值。颜色只标出局部变化，验收使用未舍入数值。", 21, v.muted)
    text(1744, 633, "金色帧号为追加组", 21, v.gold, right=True)
    d.line((48, 674, 1744, 674), "#334857", 2)
    text(48, 719, "中央亮度 MAE 增量", 28, v.white, bold=True)
    text(
        1744,
        719,
        "下表只取 F016、F103、F229 三个指定机位的平均值。青色表示误差未增加。",
        22,
        v.muted,
        right=True,
    )
    for i, (k, title) in enumerate(names):
        x = 48 + i * 343
        text(x, 788, title, 23, v.white)
        avg = mean(table(k)[2])
        fg = v.teal if avg <= 0 else v.rose
        d.rounded_rectangle((x, 828, x + 297, 884), 6, "#163d3a" if avg <= 0 else "#502d30")
        text(x + 278, 855, f"{avg:+.5f}", 26, fg, right=True, mono=True, bold=True)
    out.save(here / "drift.png")


if __name__ == "__main__":
    build()
