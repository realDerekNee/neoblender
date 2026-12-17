#!/usr/bin/env python3
"""Generate the README benchmark charts as static SVG (light + dark, English + Chinese).

usage: make_charts.py <out dir>

Every number below is copied from a report; the source is next to it.
Palettes were checked with the dataviz validator (blue ordinal ramp for the three
quality tiers; blue/orange for two series) against GitHub's light (#ffffff) and
dark (#0d1117) page colours.
"""
import os
import sys
from xml.sax.saxutils import escape

# ---------------------------------------------------------------- data
SCENES = ["glass", "caustics", "turntable", "robot", "flange", "pavilion"]
SCENE_NAMES = {
    "en": {"glass": "Glass", "caustics": "Caustics", "turntable": "Product turntable",
           "robot": "Robot arm", "flange": "Precision flange", "pavilion": "Pavilion"},
    "zh": {"glass": "玻璃", "caustics": "焦散", "turntable": "产品转台",
           "robot": "机械臂", "flange": "精密法兰", "pavilion": "展亭"},
}
# Speed-up over Cycles at equal quality, tiers = NeoBlender's own-reference PSNR at 4 / 16 / 128 spp.
# Mac: glass, caustics: round 16 eq/REPORT.md (regenerated 12-06 after the nvidia-r5-metal merge re-ran them on the
#      NeoBlender side); turntable, robot, flange, pavilion: re-run 12-16 after their camera / bolt change
#      (neoblender-reports/reframe-1216/eq/REPORT.md, v0.2-dev e7f56da + the new examples), Mac mini M4 Pro,
#      NeoBlender Metal vs Cycles Metal (Blender 5.3.0), 1280x720.
MAC = {
    "glass": (5.37, 3.38, 2.03), "caustics": (5.33, 3.40, 1.48), "turntable": (6.05, 4.49, 2.71),
    "robot": (7.38, 4.20, 2.23), "flange": (7.09, 3.82, 2.08), "pavilion": (5.76, 2.30, 1.26),
}
# NVIDIA: round 3 report (neoblender-nvidia/results/round3/REPORT_zh.md), RTX PRO 6000 Blackwell,
#         NeoBlender OptiX+CUDA vs Cycles OptiX, 1280x720, commit 3527c95 (turntable, robot, flange and pavilion
#         with their earlier cameras / bolts: not re-run on NVIDIA).
NV = {
    "glass": (5.6, 4.2, 3.5), "caustics": (5.1, 4.5, 5.7), "turntable": (4.6, 5.0, 4.3),
    "robot": (7.1, 6.2, 3.5), "flange": (5.5, 4.1, 3.2), "pavilion": (5.4, 4.5, 3.2),
}
# Agent eval: bench/eval/results/sub_v3/summary.md (24 tasks x 3 samples, Claude Code, git 4555fe1).
# (model, bpy pass@1 %, DSL pass@1 %, bpy code tokens, DSL code tokens)
AGENTS = [
    ("Claude Haiku 5.5", 91.7, 98.6, 782, 180),
    ("Claude Sonnet 5.5", 91.7, 100.0, 532, 244),
    ("Claude Opus 5.5", 94.4, 100.0, 585, 181),
    ("Claude Fable 5.2", 90.3, 100.0, 785, 177),
]
# bpy scripts, native NeoBlender vs resident Blender, ms per script including CLI start and GLB export:
# round 15 report (neoblender-reports/round15-macbook/REPORT.md section 3), MacBook, Blender 5.2.3.
BPY = [
    ("plate holes", 81.92, 379.39), ("snowman", 68.42, 127.04), ("product shot", 67.56, 90.42),
    ("shelf", 68.76, 81.12), ("cube", 65.99, 69.80), ("rounded block", 68.68, 71.51),
]
BPY_ZH = {"plate holes": "打孔板", "snowman": "雪人", "product shot": "产品图", "shelf": "置物架",
          "cube": "立方体", "rounded block": "圆角块"}

# ---------------------------------------------------------------- theme
THEMES = {
    "light": dict(text="#1f2328", text2="#59636e", muted="#818b98", grid="#d1d9e0", ref="#59636e",
                  tiers=("#86b6ef", "#3987e5", "#1c5cab"), s1="#2a78d6", s2="#eb6834", link="#c8d1da",
                  surface="#ffffff"),
    "dark": dict(text="#f0f6fc", text2="#9198a1", muted="#7d8590", grid="#3d444d", ref="#9198a1",
                 tiers=("#184f95", "#2a78d6", "#86b6ef"), s1="#3987e5", s2="#d95926", link="#3d444d",
                 surface="#0d1117"),
}
FONT = ("-apple-system,BlinkMacSystemFont,'Segoe UI','Noto Sans',Helvetica,Arial,"
        "'PingFang SC','Hiragino Sans GB','Microsoft YaHei','Noto Sans CJK SC',sans-serif")

TXT = {
    "en": {
        "speed_title": "Speed-up over Blender Cycles at equal image quality",
        "speed_sub": "Each bar: Cycles time ÷ NeoBlender time to reach the same PSNR. 1280×720, same machine.",
        "tiers": ("Preview (4 spp quality)", "Medium (16 spp)", "High (128 spp)"),
        "mac": "Apple M4 Pro (Mac mini) · NeoBlender Metal vs Cycles Metal",
        "nv": "NVIDIA RTX PRO 6000 · NeoBlender OptiX + CUDA vs Cycles OptiX",
        "cycles": "Cycles 1×",
        "agent_title": "Agents get 3D right more often in the NeoBlender DSL, with a third of the code",
        "agent_sub": "24 modeling / scene / material / animation tasks × 3 samples per model, scored on geometry and checks.",
        "pass": "Pass on the first try",
        "code": "Code per answer (tokens, mean)",
        "dsl": "NeoBlender DSL",
        "bpy": "Blender bpy",
        "bpy_title": "Your bpy scripts, run natively: wall time per script",
        "bpy_sub": "Whole command incl. process start and GLB export; Blender already warm in its resident daemon.",
        "nb_native": "NeoBlender (native bpy)",
        "blender": "Blender 5.2 (resident)",
        "ms": "ms",
    },
    "zh": {
        "speed_title": "同画质下比 Blender Cycles 快多少倍",
        "speed_sub": "每根条 = Cycles 达到同一 PSNR 的时间 ÷ NeoBlender 的时间。1280×720，同一台机器。",
        "tiers": ("预览档（4 spp 画质）", "中档（16 spp）", "高画质档（128 spp）"),
        "mac": "Apple M4 Pro（Mac mini）· NeoBlender Metal 对 Cycles Metal",
        "nv": "NVIDIA RTX PRO 6000 · NeoBlender OptiX + CUDA 对 Cycles OptiX",
        "cycles": "Cycles 1×",
        "agent_title": "Agent 用 NeoBlender DSL 写 3D：一次写对更多，代码约为三分之一",
        "agent_sub": "24 个建模 / 场景 / 材质 / 动画任务，每个模型每题 3 次，按几何和检查项打分。",
        "pass": "一次写对的比例",
        "code": "每个答案的代码量（token，均值）",
        "dsl": "NeoBlender DSL",
        "bpy": "Blender bpy",
        "bpy_title": "原生跑 bpy 脚本：每个脚本的整条命令耗时",
        "bpy_sub": "含进程启动和 GLB 导出；Blender 已在常驻进程里热着。",
        "nb_native": "NeoBlender（原生 bpy）",
        "blender": "Blender 5.2（常驻）",
        "ms": "毫秒",
    },
}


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
        """Horizontal bar from baseline x0: square at the baseline, 4px rounded data end."""
        if length <= 0:
            return
        r = min(r, length, thick / 2)
        x1 = x0 + length
        self.parts.append(
            f'<path d="M{x0:.1f},{y:.1f} H{x1 - r:.1f} Q{x1:.1f},{y:.1f} {x1:.1f},{y + r:.1f} '
            f'V{y + thick - r:.1f} Q{x1:.1f},{y + thick:.1f} {x1 - r:.1f},{y + thick:.1f} H{x0:.1f} Z" '
            f'fill="{color}"/>')

    def dot(self, x, y, color, r=5):
        self.parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r + 2}" fill="{self.t["surface"]}"/>'
                          f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{color}"/>')

    def swatch(self, x, y, color, label):
        self.parts.append(f'<rect x="{x}" y="{y - 9}" width="12" height="12" rx="3" fill="{color}"/>')
        self.text(x + 18, y + 1, label, 13, "text2")

    def render(self):
        return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {self.h}" width="{self.w}" '
                f'height="{self.h}" font-family="{FONT}" role="img" aria-label="{escape(self.title)}">'
                f'<title>{escape(self.title)}</title>' + "".join(self.parts) + "</svg>\n")


def text_w(s, size):
    """Rough text width for layout (CJK counts as a full em)."""
    return sum(size * (1.0 if ord(ch) > 0x2e80 else 0.56) for ch in s)


def speed_chart(theme, lang):
    L = TXT[lang]
    W, label_w = 860, 150
    x0, x1, vmax = 24 + label_w, W - 60, 9.0
    sx = (x1 - x0) / vmax
    thick, gap, pitch = 9, 2, 46
    rows_h = pitch * len(SCENES)
    panel_h = 44 + rows_h + 26
    H = 74 + 36 + panel_h * 2 + 10
    s = Svg(W, H, theme, L["speed_title"])
    s.text(24, 30, L["speed_title"], 18, "text", 600)
    s.text(24, 52, L["speed_sub"], 13, "text2")
    lx = 24
    for i, name in enumerate(L["tiers"]):
        s.swatch(lx, 86, s.t["tiers"][i], name)
        lx += 30 + text_w(name, 13)
    y = 110
    for key, data in (("mac", MAC), ("nv", NV)):
        s.text(24, y + 22, L[key], 15, "text", 600)
        top = y + 40
        bottom = top + rows_h
        for v in (2, 4, 6, 8):
            gx = x0 + v * sx
            s.line(gx, top - 4, gx, bottom, "grid")
            s.text(gx, bottom + 16, f"{v}×", 12, "muted", anchor="middle")
        for r, sc in enumerate(SCENES):
            ry = top + r * pitch
            group_h = 3 * thick + 2 * gap
            s.text(x0 - 12, ry + group_h / 2 + 4.5, SCENE_NAMES[lang][sc], 13, "text", anchor="end")
            for t in range(3):
                v = data[sc][t]
                by = ry + t * (thick + gap)
                s.hbar(x0, by, v * sx, thick, s.t["tiers"][t])
                s.text(x0 + v * sx + 6, by + thick - 0.5, f"{v:.1f}×", 11.5, "text2",
                       extra=' font-variant-numeric="tabular-nums"')
        cx = x0 + 1 * sx
        s.line(cx, top - 4, cx, bottom, "ref", 1.5)
        s.line(x0, top - 4, x0, bottom, "grid")
        s.text(cx + 18, bottom + 16, L["cycles"], 12, "text2", 600, anchor="end")
        y += panel_h
    return s.render()


def agent_chart(theme, lang):
    L = TXT[lang]
    W, label_w = 760, 150
    x0 = 24 + label_w
    x1 = W - 70
    pitch = 40
    rows_h = pitch * len(AGENTS)
    pa_h = 40 + rows_h + 28
    pb_pitch = 46
    pb_h = 40 + pb_pitch * len(AGENTS) + 28
    H = 74 + 34 + pa_h + pb_h + 6
    s = Svg(W, H, theme, L["agent_title"])
    s.text(24, 30, L["agent_title"], 18, "text", 600)
    s.text(24, 52, L["agent_sub"], 13, "text2")
    s.swatch(24, 86, s.t["s1"], L["dsl"])
    s.swatch(24 + 30 + text_w(L["dsl"], 13) + 6, 86, s.t["s2"], L["bpy"])
    # Panel A: pass rate dot plot, 85..100 %
    y = 108
    s.text(24, y + 20, L["pass"], 15, "text", 600)
    top, lo, hi = y + 38, 85.0, 100.0
    sx = (x1 - x0) / (hi - lo)
    bottom = top + rows_h
    for v in (85, 90, 95, 100):
        gx = x0 + (v - lo) * sx
        s.line(gx, top - 4, gx, bottom - 8, "grid")
        s.text(gx, bottom + 8, f"{v}%", 12, "muted", anchor="middle")
    for i, (m, pb, pd, _, _) in enumerate(AGENTS):
        cy = top + i * pitch + 12
        s.text(x0 - 12, cy + 4.5, m, 13, "text", anchor="end")
        xb, xd = x0 + (pb - lo) * sx, x0 + (pd - lo) * sx
        s.line(xb, cy, xd, cy, "link", 2)
        s.dot(xb, cy, s.t["s2"])
        s.dot(xd, cy, s.t["s1"])
        s.text(xb - 10, cy + 4.5, f"{pb:.1f}%", 12, "text2", anchor="end")
        s.text(xd + 10, cy + 4.5, f"{pd:.1f}%", 12, "text", 600)
    # Panel B: code tokens, bars from zero
    y += pa_h
    s.text(24, y + 20, L["code"], 15, "text", 600)
    top, vmax = y + 38, 900.0
    sx = (x1 - x0) / vmax
    thick, gap = 12, 2
    bottom = top + pb_pitch * len(AGENTS) - 10
    for v in (200, 400, 600, 800):
        gx = x0 + v * sx
        s.line(gx, top - 4, gx, bottom, "grid")
        s.text(gx, bottom + 16, f"{v}", 12, "muted", anchor="middle")
    s.line(x0, top - 4, x0, bottom, "grid")
    for i, (m, _, _, cb, cd) in enumerate(AGENTS):
        ry = top + i * pb_pitch
        s.text(x0 - 12, ry + thick + 5, m, 13, "text", anchor="end")
        s.hbar(x0, ry, cd * sx, thick, s.t["s1"])
        s.text(x0 + cd * sx + 6, ry + thick - 1.5, f"{cd}", 11.5, "text2")
        s.hbar(x0, ry + thick + gap, cb * sx, thick, s.t["s2"])
        s.text(x0 + cb * sx + 6, ry + 2 * thick + gap - 1.5, f"{cb}", 11.5, "text2")
    return s.render()


def bpy_chart(theme, lang):
    L = TXT[lang]
    W, label_w = 760, 130
    x0 = 24 + label_w
    x1 = W - 90
    vmax = 400.0
    sx = (x1 - x0) / vmax
    thick, gap, pitch = 12, 2, 44
    rows_h = pitch * len(BPY)
    H = 74 + 34 + 12 + rows_h + 24
    s = Svg(W, H, theme, L["bpy_title"])
    s.text(24, 30, L["bpy_title"], 18, "text", 600)
    s.text(24, 52, L["bpy_sub"], 13, "text2")
    s.swatch(24, 86, s.t["s1"], L["nb_native"])
    s.swatch(24 + 30 + text_w(L["nb_native"], 13) + 6, 86, s.t["s2"], L["blender"])
    top = 120
    bottom = top + rows_h - 14
    for v in (100, 200, 300, 400):
        gx = x0 + v * sx
        s.line(gx, top - 4, gx, bottom, "grid")
        s.text(gx, bottom + 16, f"{v} {L['ms']}" if v == 400 else f"{v}", 12, "muted", anchor="middle")
    s.line(x0, top - 4, x0, bottom, "grid")
    for i, (name, nb, bl) in enumerate(BPY):
        ry = top + i * pitch
        nm = BPY_ZH[name] if lang == "zh" else name
        s.text(x0 - 12, ry + thick + 5, nm, 13, "text", anchor="end")
        s.hbar(x0, ry, nb * sx, thick, s.t["s1"])
        s.text(x0 + nb * sx + 6, ry + thick - 1.5, f"{nb:.0f}", 11.5, "text2")
        s.hbar(x0, ry + thick + gap, bl * sx, thick, s.t["s2"])
        s.text(x0 + bl * sx + 6, ry + 2 * thick + gap - 1.5, f"{bl:.0f}  ({bl / nb:.2f}×)", 11.5, "text2")
    return s.render()


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    for lang in ("en", "zh"):
        suffix = "" if lang == "en" else "-zh"
        for theme in ("light", "dark"):
            for name, fn in (("speed", speed_chart), ("agents", agent_chart), ("bpy", bpy_chart)):
                path = os.path.join(out, f"chart-{name}{suffix}-{theme}.svg")
                with open(path, "w") as f:
                    f.write(fn(theme, lang))
                print(path, os.path.getsize(path))


if __name__ == "__main__":
    main()
