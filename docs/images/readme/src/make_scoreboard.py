#!/usr/bin/env python3
"""README charts from results.json: the full-suite scoreboard and the first-frame race.

usage: make_scoreboard.py <results.json> <out dir>

Writes scoreboard-{en,zh}-{light,dark}.svg and firstframe-{en,zh}-{light,dark}.svg.
Static SVG (GitHub serves it as an <img>, so no hover layer). Colours checked with the
dataviz validator: accent #4d7c0f on #ffffff and #65a30d on #0d1117 (lightness band,
chroma, contrast >= 3:1); Cycles grey #8c959f / #6e7681 (contrast >= 3:1).
"""
import json
import math
import os
import sys
from xml.sax.saxutils import escape

THEMES = {
    "light": dict(surface="#ffffff", card="#f6f8fa", text="#1f2328", text2="#59636e", muted="#818b98", grid="#d8dee4",
                  axis="#afb8c1", accent="#4d7c0f", accent_soft="#4d7c0f", cycles="#8c959f"),
    "dark": dict(surface="#0d1117", card="#151b23", text="#f0f6fc", text2="#9198a1", muted="#7d8590", grid="#262c36",
                 axis="#3d444d", accent="#65a30d", accent_soft="#65a30d", cycles="#6e7681"),
}
FONT = ("-apple-system,BlinkMacSystemFont,'Segoe UI','Noto Sans',Helvetica,Arial,"
        "'PingFang SC','Hiragino Sans GB','Microsoft YaHei','Noto Sans CJK SC',sans-serif")

TXT = {
    "en": dict(
        title_all="Faster than Blender Cycles on every scene",
        title_some="Speed against Blender Cycles, scene by scene",
        sub="{n} scenes · same image quality · one build · {machine}",
        mean="All scenes",
        mean_detail="geometric mean",
        cycles="Cycles",
        ff_title="First image in {t} s",
        ff_sub="From opening a Blender scene to the first clean image. Same Mac, same quality bar.",
        ed_label="Then every edit, back on screen in",
        ed_sub="median · {n} of {n} edits under {lim} ms",
        ed_kinds="{k}",
        neo="NeoBlender",
        s="s",
    ),
    "zh": dict(
        title_all="每个场景都比 Blender Cycles 快",
        title_some="逐个场景对比 Blender Cycles",
        sub="{n} 个场景 · 同画质 · 同一个版本 · {machine}",
        mean="全部场景",
        mean_detail="几何平均",
        cycles="Cycles",
        ff_title="打开场景，{t} 秒出图",
        ff_sub="从打开 Blender 场景到第一张干净的图。同一台 Mac，同一画质门槛。",
        ed_label="之后每次改动，重新出图只要",
        ed_sub="中位数 · {n} 次改动全部低于 {lim} ms",
        ed_kinds="{k}",
        neo="NeoBlender",
        s="秒",
    ),
}


def geomean(xs):
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


def fmt_x(x):
    return f"{x:.1f}×" if x >= 1.0 else f"{x:.2f}×"


def text_w(s, size):
    """Rough text width for layout (CJK counts as a full em)."""
    return sum(size * (1.0 if ord(ch) > 0x2e80 else 0.56) for ch in s)


class Svg:
    def __init__(self, w, h, theme, title):
        self.w, self.h, self.t = w, h, THEMES[theme]
        self.parts = []
        self.title = title

    def text(self, x, y, s, size=13, color="text", weight=400, anchor="start", extra=""):
        c = self.t.get(color, color)
        self.parts.append(
            f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" fill="{c}" '
            f'text-anchor="{anchor}"{extra}>{escape(s)}</text>')

    def line(self, x1, y1, x2, y2, color="grid", width=1):
        c = self.t.get(color, color)
        self.parts.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{c}" '
                          f'stroke-width="{width}"/>')

    def hbar(self, x0, y, length, thick, color, r=4):
        """Horizontal bar from baseline x0: square at the baseline, rounded data end."""
        if length <= 0:
            return
        c = self.t.get(color, color)
        r = min(r, length, thick / 2)
        x1 = x0 + length
        self.parts.append(
            f'<path d="M{x0:.1f},{y:.1f} H{x1 - r:.1f} Q{x1:.1f},{y:.1f} {x1:.1f},{y + r:.1f} '
            f'V{y + thick - r:.1f} Q{x1:.1f},{y + thick:.1f} {x1 - r:.1f},{y + thick:.1f} H{x0:.1f} Z" '
            f'fill="{c}"/>')

    def render(self):
        return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {self.h}" width="{self.w}" '
                f'height="{self.h}" font-family="{FONT}" role="img" aria-label="{escape(self.title)}">'
                f'<title>{escape(self.title)}</title>'
                f'<rect x="0.5" y="0.5" width="{self.w - 1}" height="{self.h - 1}" rx="16" fill="{self.t["card"]}" '
                f'stroke="{self.t["grid"]}"/>'
                + "".join(self.parts) + "</svg>\n")


def nice_max(v):
    for step in (2, 4, 5, 6, 8, 10, 12, 14, 15, 16, 20):
        if v <= step:
            return step
    return math.ceil(v / 5) * 5


def scoreboard(res, theme, lang):
    L = TXT[lang]
    suite = res["suite"]
    scenes = sorted(suite["scenes"], key=lambda s: -s["x"])
    xs = [s["x"] for s in scenes]
    g = geomean(xs)
    title = L["title_all"] if min(xs) > 1.0 else L["title_some"]
    W = 1280
    x0, x1 = 400, 1110
    vmax = nice_max(max(xs + [g]) * 1.08)
    sx = (x1 - x0) / vmax
    pitch, top = 66, 196
    mean_h = 92
    H = top + mean_h + pitch * len(scenes) + 70
    s = Svg(W, H, theme, f"{title}: {fmt_x(g)} {L['mean_detail']}")
    s.text(56, 70, title, 36, "text", 650)
    s.text(56, 112, L["sub"].format(n=len(scenes), machine=suite["machine"][lang]), 21, "text2")
    s.text(56, 144, suite["quality"][lang] + " · " + suite["resolution"], 18, "muted")

    plot_top = top - 16
    plot_bottom = top + mean_h + pitch * len(scenes) - 10
    # gridlines at whole multiples
    step = 1 if vmax <= 8 else 2
    for v in range(step, int(vmax) + 1, step):
        gx = x0 + v * sx
        if v == 1:
            continue
        s.line(gx, plot_top, gx, plot_bottom, "grid")
        s.text(gx, plot_bottom + 30, f"{v}×", 17, "muted", anchor="middle")
    s.line(x0, plot_top, x0, plot_bottom, "axis")

    # geometric mean row
    y = top
    s.text(x0 - 24, y + 26, L["mean"], 26, "text", 650, anchor="end")
    s.text(x0 - 24, y + 52, L["mean_detail"], 18, "muted", anchor="end")
    s.hbar(x0, y + 4, g * sx, 34, "accent", r=6)
    s.text(x0 + g * sx + 16, y + 36, fmt_x(g), 40, "text", 700)
    s.line(56, y + mean_h - 22, W - 56, y + mean_h - 22, "grid")

    # scene rows
    y += mean_h
    for sc in scenes:
        name = sc[lang]
        detail = sc["detail_" + lang]
        s.text(x0 - 24, y + 22, name, 22, "text", 500, anchor="end")
        s.text(x0 - 24, y + 45, detail, 16, "muted", anchor="end")
        s.hbar(x0, y + 10, sc["x"] * sx, 22, "accent_soft", r=4)
        s.text(x0 + sc["x"] * sx + 12, y + 29, fmt_x(sc["x"]), 23, "text", 600)
        y += pitch

    # Cycles = 1x reference
    cx = x0 + 1 * sx
    s.line(cx, plot_top, cx, plot_bottom, "cycles", 2)
    s.text(cx, plot_bottom + 30, f"1× {L['cycles']}", 17, "text2", 600, anchor="middle")
    return s.render()


def firstframe(res, theme, lang):
    L = TXT[lang]
    ff = res["first_frame"]
    ed = ff["edits"]
    W = 1280
    scenes = ff["scenes"]
    x0, x1 = 250, 660
    vmax = max(max(sc["neo_s"], sc["cycles_s"]) for sc in scenes) * 1.04
    sx = (x1 - x0) / vmax
    pitch = 120
    H = max(170 + pitch * len(scenes) + 30, 430)
    fastest = min(sc["neo_s"] for sc in scenes)
    title = L["ff_title"].format(t=f"{fastest:.1f}")
    s = Svg(W, H, theme, title)
    s.text(56, 70, title, 36, "text", 650)
    s.text(56, 110, L["ff_sub"], 21, "text2")
    y = 160
    for sc in scenes:
        s.text(x0 - 24, y + 30, sc[lang], 24, "text", 600, anchor="end")
        s.text(x0 - 24, y + 56, sc["detail_" + lang], 16, "muted", anchor="end")
        for k, (who, v, col, wgt) in enumerate(((L["neo"], sc["neo_s"], "accent", 650),
                                                 (L["cycles"], sc["cycles_s"], "cycles", 400))):
            by = y + 8 + k * 40
            s.hbar(x0, by, v * sx, 26, col, r=5)
            s.text(x0 + v * sx + 12, by + 21, f"{v:.2f} {L['s']}", 21, "text", wgt)
            s.text(x0 + v * sx + 12 + text_w(f"{v:.2f} {L['s']}", 21) + 10, by + 21, who, 17, "muted")
        y += pitch
    s.line(x0, 156, x0, y - 24, "axis")
    # edits: one hero figure
    ex = 880
    s.line(ex - 44, 150, ex - 44, H - 40, "grid")
    s.text(ex, 196, L["ed_label"], 21, "text2")
    s.text(ex, 290, f"{ed['median_ms']:.0f} ms", 84, "text", 700)
    s.text(ex, 334, L["ed_sub"].format(n=ed["count"], lim=ed["under_ms"]), 19, "text2")
    kinds = [k.strip() for k in ed["kinds_" + lang].replace("、", ",").split(",")]
    sep = "、" if lang == "zh" else ", "
    half = (len(kinds) + 1) // 2
    s.text(ex, 366, sep.join(kinds[:half]), 17, "muted")
    s.text(ex, 390, sep.join(kinds[half:]), 17, "muted")
    return s.render()


def main():
    res = json.load(open(sys.argv[1]))
    out = sys.argv[2]
    os.makedirs(out, exist_ok=True)
    for lang in ("en", "zh"):
        for theme in ("light", "dark"):
            for name, fn in (("scoreboard", scoreboard), ("firstframe", firstframe)):
                path = os.path.join(out, f"{name}-{lang}-{theme}.svg")
                with open(path, "w") as f:
                    f.write(fn(res, theme, lang))
                print(path, os.path.getsize(path))
    g = geomean([s["x"] for s in res["suite"]["scenes"]])
    print(f"suite geomean {g:.3f}x over {len(res['suite']['scenes'])} scenes")


if __name__ == "__main__":
    main()
