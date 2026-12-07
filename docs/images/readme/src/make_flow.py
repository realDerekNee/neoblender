#!/usr/bin/env python3
"""README "What it is" diagram as SVG: three inputs -> one scene IR -> three outputs.
Wide (horizontal) and narrow (vertical, for phones) layouts, light + dark, English + Chinese.

usage: make_flow.py <out dir>
"""
import os
import sys
from xml.sax.saxutils import escape

FONT = ("-apple-system,BlinkMacSystemFont,'Segoe UI','Noto Sans',Helvetica,Arial,"
        "'PingFang SC','Hiragino Sans GB','Microsoft YaHei','Noto Sans CJK SC',sans-serif")
MONO = "ui-monospace,SFMono-Regular,'SF Mono',Menlo,Consolas,monospace"

COPY = {
    "en": dict(
        inputs=[("NeoBlender DSL", ".nb scenes"), ("Your bpy scripts", ".py, run natively"),
                ("A live three.js page", "WebGL capture")],
        core=("One scene IR", "mesh kernel · rigs · animation · lint"),
        outputs=[("Images and video", "PNG · MP4/GIF · SVG drawings"), ("3D files", ".glb · .usda · .obj · .stl · .3mf"),
                 ("Blender", "native .blend (optional)")],
        title="Three ways in, one scene, every format out"),
    "zh": dict(
        inputs=[("NeoBlender DSL", ".nb 场景"), ("你的 bpy 脚本", ".py，原生运行"), ("运行中的 three.js 网页", "WebGL 捕获")],
        core=("同一套场景 IR", "网格内核 · 骨骼 · 动画 · 检查"),
        outputs=[("图片和视频", "PNG · MP4/GIF · SVG 图纸"), ("3D 文件", ".glb · .usda · .obj · .stl · .3mf"),
                 ("Blender", "原生 .blend（可选）")],
        title="三种入口，同一个场景，导出各种格式"),
}

THEMES = {
    "light": dict(box="#f6f8fa", border="#d1d9e0", core="#ffffff", core_border="#65a30d", ink="#1f2328",
                  sub="#59636e", line="#8c959f"),
    "dark": dict(box="#151b23", border="#3d444d", core="#0d1117", core_border="#bef264", ink="#f0f6fc",
                 sub="#9198a1", line="#6e7681"),
}


def t(x, y, s, size, color, weight=400, anchor="start", mono=False):
    fam = f' font-family="{MONO}"' if mono else ""
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" fill="{color}" '
            f'text-anchor="{anchor}"{fam}>{escape(s)}</text>')


def box(x, y, w, h, fill, stroke, sw=1, r=10):
    return (f'<rect x="{x + sw / 2:.1f}" y="{y + sw / 2:.1f}" width="{w - sw:.1f}" height="{h - sw:.1f}" rx="{r}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')


def arrow_head(x, y, dx, dy, color, s=6):
    # small filled triangle pointing along (dx, dy) with its tip at (x, y)
    import math
    n = math.hypot(dx, dy)
    ux, uy = dx / n, dy / n
    px, py = -uy, ux
    pts = [(x, y), (x - ux * s * 1.4 + px * s * 0.7, y - uy * s * 1.4 + py * s * 0.7),
           (x - ux * s * 1.4 - px * s * 0.7, y - uy * s * 1.4 - py * s * 0.7)]
    return '<polygon points="' + " ".join(f"{a:.1f},{b:.1f}" for a, b in pts) + f'" fill="{color}"/>'


def is_mono(s):
    return False  # one typeface throughout; monospace extensions overflow the wide boxes


def wide(lang, theme):
    c, th = COPY[lang], THEMES[theme]
    W, H = 880, 232
    bw, bh, gap = 232, 60, 14
    cx0, cw = 312, 256
    ox0 = W - bw
    top = (H - (3 * bh + 2 * gap)) / 2
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
           f'font-family="{FONT}" role="img" aria-label="{escape(c["title"])}"><title>{escape(c["title"])}</title>']
    core_h = 3 * bh + 2 * gap
    core_y = top
    mid = core_y + core_h / 2
    for i, (a, b) in enumerate(c["inputs"]):
        y = top + i * (bh + gap)
        out.append(box(0, y, bw, bh, th["box"], th["border"]))
        out.append(t(16, y + 25, a, 15, th["ink"], 600))
        out.append(t(16, y + 45, b, 12.5, th["sub"], mono=is_mono(b)))
        y0 = y + bh / 2
        x1, x2 = bw + 2, cx0 - 4
        out.append(f'<path d="M{x1},{y0:.1f} C{x1 + 40},{y0:.1f} {x2 - 40},{mid:.1f} {x2 - 9},{mid:.1f}" '
                   f'fill="none" stroke="{th["line"]}" stroke-width="1.5"/>')
    out.append(arrow_head(cx0 - 3, mid, 1, 0, th["line"]))
    out.append(box(cx0, core_y, cw, core_h, th["core"], th["core_border"], sw=2, r=14))
    out.append(t(cx0 + cw / 2, mid - 6, c["core"][0], 19, th["ink"], 650, "middle"))
    out.append(t(cx0 + cw / 2, mid + 18, c["core"][1], 12.5, th["sub"], 400, "middle"))
    for j, (a, b) in enumerate(c["outputs"]):
        y = top + j * (bh + gap)
        y1 = y + bh / 2
        x1, x2 = cx0 + cw + 4, ox0 - 2
        out.append(f'<path d="M{x1 + 9},{mid:.1f} C{x1 + 40},{mid:.1f} {x2 - 40},{y1:.1f} {x2 - 8},{y1:.1f}" '
                   f'fill="none" stroke="{th["line"]}" stroke-width="1.5"/>')
        out.append(arrow_head(x2, y1, 1, 0, th["line"]))
        out.append(box(ox0, y, bw, bh, th["box"], th["border"]))
        out.append(t(ox0 + 16, y + 25, a, 15, th["ink"], 600))
        out.append(t(ox0 + 16, y + 45, b, 12.5, th["sub"], mono=is_mono(b)))
    out.append("</svg>\n")
    return "".join(out)


def narrow(lang, theme):
    c, th = COPY[lang], THEMES[theme]
    W = 400
    bh, gap, ag = 58, 8, 40
    y = 1
    out = []
    for a, b in c["inputs"]:
        out.append(box(0, y, W, bh, th["box"], th["border"]))
        out.append(t(16, y + 25, a, 16, th["ink"], 600))
        out.append(t(16, y + 45, b, 13.5, th["sub"], mono=is_mono(b)))
        y += bh + gap
    y -= gap

    def down(y0):
        x = W / 2
        return (f'<line x1="{x}" y1="{y0 + 6}" x2="{x}" y2="{y0 + ag - 12}" stroke="{th["line"]}" stroke-width="1.5"/>'
                + arrow_head(x, y0 + ag - 4, 0, 1, th["line"]))

    out.append(down(y))
    y += ag
    ch = 84
    out.append(box(0, y, W, ch, th["core"], th["core_border"], sw=2, r=14))
    out.append(t(W / 2, y + 37, c["core"][0], 20, th["ink"], 650, "middle"))
    out.append(t(W / 2, y + 62, c["core"][1], 13.5, th["sub"], 400, "middle"))
    y += ch
    out.append(down(y))
    y += ag
    for a, b in c["outputs"]:
        out.append(box(0, y, W, bh, th["box"], th["border"]))
        out.append(t(16, y + 25, a, 16, th["ink"], 600))
        out.append(t(16, y + 45, b, 13.5, th["sub"], mono=is_mono(b)))
        y += bh + gap
    H = y - gap + 1
    head = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H:.0f}" width="{W}" height="{H:.0f}" '
            f'font-family="{FONT}" role="img" aria-label="{escape(c["title"])}"><title>{escape(c["title"])}</title>')
    return head + "".join(out) + "</svg>\n"


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    for lang in ("en", "zh"):
        sfx = "" if lang == "en" else "-zh"
        for theme in ("light", "dark"):
            for name, fn in (("", wide), ("-narrow", narrow)):
                p = os.path.join(out, f"flow{sfx}{name}-{theme}.svg")
                with open(p, "w") as f:
                    f.write(fn(lang, theme))
                print(p, os.path.getsize(p))


if __name__ == "__main__":
    main()
