#!/usr/bin/env python3
"""README headline numbers as a scalable SVG card: wide (3x2) and narrow (2x3) layouts, light + dark, en + zh.

usage: make_statcard.py <out dir>
Sources are the same reports as make_charts.py (see there).
"""
import os
import sys
from xml.sax.saxutils import escape

FONT = ("-apple-system,BlinkMacSystemFont,'Segoe UI','Noto Sans',Helvetica,Arial,"
        "'PingFang SC','Hiragino Sans GB','Microsoft YaHei','Noto Sans CJK SC',sans-serif")

# (number, label, sub); a label/sub may hold "\n" for the narrow layout's line break.
STATS = {
    "en": [
        ("3.2–5.7×", "faster than Cycles,\nhigh quality", "NVIDIA RTX PRO 6000"),
        ("5.1–8.2×", "faster than Cycles,\npreview quality", "Apple M4 Pro · high\nquality 1.2–3.1×"),
        ("7.5×", "faster path-traced\nanimation", "same quality as Cycles"),
        ("2.1 s", "first render on a\nfresh machine", "NVIDIA · was 10.5 s"),
        ("346 / 363", "agent-written bpy\nscripts run natively", "16 of the other 17 fail\nin real Blender too"),
        ("98.6–100%", "agents right on\nthe first try", "with the DSL · bpy\n90.3–94.4%"),
    ],
    "zh": [
        ("3.2–5.7 倍", "高画质比 Cycles 快", "NVIDIA RTX PRO 6000"),
        ("5.1–8.2 倍", "预览画质比 Cycles 快", "Apple M4 Pro · 高画质\n1.2–3.1 倍"),
        ("7.5 倍", "路径追踪动画更快", "和 Cycles 同画质"),
        ("2.1 秒", "全新机器上第一次出图", "NVIDIA · 原来 10.5 秒"),
        ("346 / 363", "Agent 写的 bpy 脚本原生能跑", "其余 17 个里 16 个\n真 Blender 也报错"),
        ("98.6–100%", "Agent 一次写对", "用 DSL · 用 bpy 是\n90.3–94.4%"),
    ],
}

THEMES = {
    "light": dict(card="#f6f8fa", border="#d1d9e0", num="#1f2328", label="#1f2328", sub="#59636e",
                  rule="#d8dee4", accent="#65a30d"),
    "dark": dict(card="#151b23", border="#3d444d", num="#f0f6fc", label="#e6edf3", sub="#9198a1",
                 rule="#2a313a", accent="#bef264"),
}


def text(x, y, s, size, color, weight=400, anchor="start", tabular=False):
    extra = ' font-variant-numeric="tabular-nums"' if tabular else ""
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" fill="{color}" '
            f'text-anchor="{anchor}" letter-spacing="{-0.02 * size if size > 24 else 0:.2f}"{extra}>{escape(s)}</text>')


def card(lang, theme, narrow):
    t = THEMES[theme]
    stats = STATS[lang]
    cols = 2 if narrow else 3
    rows = (len(stats) + cols - 1) // cols
    W = 400 if narrow else 880
    cell_w = W / cols
    cell_h = 164 if narrow else 150
    pad = 20 if narrow else 28
    H = rows * cell_h
    num_size = 30 if narrow else 38
    label_size = 14 if narrow else 15
    sub_size = 12 if narrow else 13
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
           f'font-family="{FONT}" role="img" aria-label="{escape(" · ".join(s[0] + " " + s[1].replace(chr(10), " ") for s in stats))}">',
           f'<rect x="0.5" y="0.5" width="{W - 1}" height="{H - 1}" rx="14" fill="{t["card"]}" stroke="{t["border"]}"/>']
    for c in range(1, cols):
        x = c * cell_w
        out.append(f'<line x1="{x:.1f}" y1="18" x2="{x:.1f}" y2="{H - 18}" stroke="{t["rule"]}"/>')
    for r in range(1, rows):
        y = r * cell_h
        out.append(f'<line x1="18" y1="{y:.1f}" x2="{W - 18}" y2="{y:.1f}" stroke="{t["rule"]}"/>')
    for i, (num, label, sub) in enumerate(stats):
        cx, cy = (i % cols) * cell_w + pad, (i // cols) * cell_h
        y = cy + (30 if narrow else 28)
        out.append(f'<rect x="{cx:.1f}" y="{y - 6:.1f}" width="22" height="3" rx="1.5" fill="{t["accent"]}"/>')
        y += num_size + 4
        out.append(text(cx, y, num, num_size, t["num"], 650, tabular=True))
        y += label_size + 12
        lines = label.split("\n")
        for ln in lines:
            out.append(text(cx, y, ln, label_size, t["label"], 500))
            y += label_size + 4
        y += 2
        subs = sub.split("\n") if narrow else [sub.replace("\n", " ")]
        for ln in subs:
            out.append(text(cx, y, ln, sub_size, t["sub"]))
            y += sub_size + 4
    out.append("</svg>\n")
    return "".join(out)


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    for lang in ("en", "zh"):
        sfx = "" if lang == "en" else "-zh"
        for theme in ("light", "dark"):
            for narrow in (False, True):
                p = os.path.join(out, f"stats{sfx}{'-narrow' if narrow else ''}-{theme}.svg")
                with open(p, "w") as f:
                    f.write(card(lang, theme, narrow))
                print(p, os.path.getsize(p))


if __name__ == "__main__":
    main()
