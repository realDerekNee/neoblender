#!/usr/bin/env python3
"""README charts from results.json: the full-suite scoreboard and the first-frame race.

usage: make_scoreboard.py <results.json> <out dir>

Writes scoreboard-{en,zh}-{light,dark}.svg and firstframe-{en,zh}-{light,dark}.svg.
Static SVG (GitHub serves it as an <img>, so no hover layer). Colours checked with the
dataviz validator: accent #4d7c0f on #ffffff and #65a30d on #0d1117 (lightness band,
chroma, contrast >= 3:1); Cycles grey #8c959f / #6e7681 (contrast >= 3:1).
"""
import math
import os
import sys
from xml.sax.saxutils import escape

from results_lib import geomean, load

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
        title_some="Against Blender Cycles, scene by scene",
        sub="{n} scenes · same image quality · one build · {machine}",
        mean="All scenes",
        mean_detail="geometric mean",
        untuned="untuned",
        title_shown="Faster than Blender Cycles at the same image quality",
        sub_shown="{n} scenes · one build ({build}) · every bar measured on the same Mac",
        sub_count="Faster than Cycles at the same image quality on {k} of {n} scenes · one build ({build})",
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
        untuned="没调过",
        title_shown="同画质，比 Blender Cycles 快",
        sub_shown="{n} 个场景 · 同一个版本（{build}）· 每根条都在同一台 Mac 上实测",
        sub_count="{n} 个场景中 {k} 个同画质快过 Cycles · 同一个版本（{build}）",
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


def fmt_x(x):
    return f"{x:.2f}×"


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

    def hbar_left(self, x0, y, length, thick, color, r=4):
        """Bar growing left from baseline x0, rounded at its (left) data end."""
        if length <= 0:
            return
        c = self.t.get(color, color)
        r = min(r, length, thick / 2)
        xl = x0 - length
        self.parts.append(
            f'<path d="M{x0:.1f},{y:.1f} H{xl + r:.1f} Q{xl:.1f},{y:.1f} {xl:.1f},{y + r:.1f} '
            f'V{y + thick - r:.1f} Q{xl:.1f},{y + thick:.1f} {xl + r:.1f},{y + thick:.1f} H{x0:.1f} Z" '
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


def log_axis(lo_v, hi_v):
    """Powers of two that bracket [lo_v, hi_v] and always include 1x."""
    lo = 2.0 ** math.floor(math.log2(min(lo_v, 1.0) / 1.15))
    hi = 2.0 ** math.ceil(math.log2(max(hi_v, 1.0) * 1.05))
    lo, hi = min(lo, 0.5), max(hi, 2.0)
    ticks, v = [], lo
    while v <= hi * 1.0001:
        ticks.append(v)
        v *= 2
    return lo, hi, ticks


def tick_label(v):
    return f"{v:g}×"


def scoreboard(res, theme, lang):
    """Speed-up per scene on a log2 axis that diverges from Cycles (1x): faster grows right in the accent,
    slower grows left in Cycles' grey. Direction and the printed value carry the meaning, colour backs it up."""
    L = TXT[lang]
    suite = res["suite"]
    passed = sorted([s for s in suite["scenes"] if s["x"] is not None], key=lambda s: -s["x"])
    failed = [s for s in suite["scenes"] if s["x"] is None]
    scenes = passed + failed
    xs = [s["x"] for s in passed]
    show_mean = suite.get("publish_geomean", True) and not failed
    g = geomean(xs) if show_mean else None
    shown_only = suite.get("show_failed") is False
    title = L["title_shown"] if shown_only else (L["title_all"] if (not failed and min(xs) > 1.0) else L["title_some"])
    W = 1280
    x0, x1 = 420, 1150
    lo, hi, ticks = log_axis(min(xs + ([g] if g else [])), max(xs + ([g] if g else [])))
    lx0 = x0 + 70  # room for a value label left of the slowest bar
    if suite.get("show_failed") is False and min(xs) >= 1.0:
        lo, lx0 = 1.0, x0 + 10  # nothing grows left of Cycles: start the axis at 1x
        ticks = [t for t in ticks if t >= 1.0]

    def X(v):
        return lx0 + (math.log2(v) - math.log2(lo)) / (math.log2(hi) - math.log2(lo)) * (x1 - lx0)

    cx = X(1.0)
    pitch, top = 66, 196
    mean_h = 92 if g else 0
    H = top + mean_h + pitch * len(scenes) + 70
    s = Svg(W, H, theme, title)
    s.text(56, 70, title, 36, "text", 650)
    if shown_only:
        sub = L["sub_shown"].format(n=len(scenes), build=suite.get("build", ""))
    elif failed:
        sub = L["sub_count"].format(k=sum(1 for x in xs if x > 1.0), n=len(scenes), build=suite.get("build", ""))
    else:
        sub = L["sub"].format(n=len(scenes), machine=suite["machine"][lang])
    s.text(56, 112, sub, 21, "text2")
    s.text(56, 144, suite["machine"][lang] + " · " + suite["engines"][lang], 18, "muted")

    plot_top = top - 16
    plot_bottom = top + mean_h + pitch * len(scenes) - 10
    for v in ticks:
        if abs(v - 1.0) < 1e-9:
            continue
        s.line(X(v), plot_top, X(v), plot_bottom, "grid")
        s.text(X(v), plot_bottom + 30, tick_label(v), 17, "muted", anchor="middle")

    def row(y, v, thick, label_size, weight, r):
        if v >= 1.0:
            s.hbar(cx, y, X(v) - cx, thick, "accent", r=r)
            s.text(X(v) + 14, y + thick / 2 + label_size * 0.36, fmt_x(v), label_size, "text", weight)
        else:
            s.hbar_left(cx, y, cx - X(v), thick, "cycles", r=r)
            s.text(X(v) - 14, y + thick / 2 + label_size * 0.36, fmt_x(v), label_size, "text", weight,
                   anchor="end")

    # geometric mean row (only when every scene passed and the mean is published)
    y = top
    if g:
        s.text(x0 - 24, y + 26, L["mean"], 26, "text", 650, anchor="end")
        s.text(x0 - 24, y + 52, L["mean_detail"], 18, "muted", anchor="end")
        row(y + 4, g, 34, 40, 700, 6)
        s.line(56, y + mean_h - 22, W - 56, y + mean_h - 22, "grid")

    # scene rows
    y += mean_h
    for sc in scenes:
        detail = sc["detail_" + lang]
        if sc.get("untuned"):
            detail = (detail + " · " if detail else "") + L["untuned"]
        s.text(x0 - 24, y + 22, sc[lang], 22, "text", 500, anchor="end")
        s.text(x0 - 24, y + 45, detail, 16, "muted", anchor="end")
        if sc["x"] is None:
            s.text(cx + 16, y + 28, sc["reason_" + lang], 20, "text2", 500)
        else:
            row(y + 10, sc["x"], 22, 23, 600, 4)
        y += pitch

    # Cycles = 1x: the line everything is measured from
    s.line(cx, plot_top, cx, plot_bottom, "cycles", 2)
    s.text(cx, plot_bottom + 30, f"1× {L['cycles']}", 17, "text2", 600, anchor="middle")
    return s.render()


def firstframe(res, theme, lang):
    L = TXT[lang]
    ff = res["first_frame"]
    ed = ff["edits"]
    W = 1280
    scenes = ff["scenes"]
    x0, x1 = 250, (660 if ed else 1060)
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
    if not ed:
        return s.render()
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
    res = load(sys.argv[1])
    out = sys.argv[2]
    os.makedirs(out, exist_ok=True)
    for lang in ("en", "zh"):
        for theme in ("light", "dark"):
            figs = [("scoreboard", scoreboard)] + ([("firstframe", firstframe)] if res["first_frame"] else [])
            for name, fn in figs:
                path = os.path.join(out, f"{name}-{lang}-{theme}.svg")
                with open(path, "w") as f:
                    f.write(fn(res, theme, lang))
                print(path, os.path.getsize(path))
    xs = [s["x"] for s in res["suite"]["scenes"] if s["x"] is not None]
    print(f"suite: {len(xs)} of {len(res['suite']['scenes'])} scenes passed")


if __name__ == "__main__":
    main()
