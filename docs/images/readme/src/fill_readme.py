#!/usr/bin/env python3
"""Write the numbers from results.json into README.md and README.zh-CN.md.

usage: fill_readme.py <results.json> <repo root>

Only the text between `<!-- results:NAME -->` and `<!-- /results:NAME -->` is replaced; everything else in
the READMEs is hand-written. Blocks: hero, scoreboard, compare, records, firstframe, film, suite-table,
records-table.
"""
import json
import math
import os
import re
import sys

IMG = "docs/images/readme"


def geomean(xs):
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


def fx(x, nd=1):
    return f"{x:.{nd}f}×"


def sec(v):
    if v < 2:
        return f"{v * 1000:,.0f} ms"
    return f"{v:.1f} s" if v < 100 else f"{v:.0f} s"


def picture(name, lang, alt, width="100%"):
    return (f'<picture>\n'
            f'  <source media="(prefers-color-scheme: dark)" srcset="{IMG}/{name}-{lang}-dark.{ext(name)}">\n'
            f'  <img src="{IMG}/{name}-{lang}-light.{ext(name)}" width="{width}" alt="{alt}">\n'
            f'</picture>')


def ext(name):
    return "jpg" if name == "records" else "svg"


def blocks(res, lang):
    zh = lang == "zh"
    suite = res["suite"]
    scenes = sorted(suite["scenes"], key=lambda s: -s["x"])
    g = geomean([s["x"] for s in scenes])
    hi = res["highlights"]["items"]
    ff = res["first_frame"]
    ed = ff["edits"]
    cmp_ = res["compare"]
    vid = res["video"]["items"]
    out = {}

    if zh:
        alt = (f"NeoBlender：Cycles 画质，全套 {len(scenes)} 个场景几何平均快 {g:.1f} 倍。"
               f"四台手机由 NeoBlender 路径追踪，一道光扫过机身。")
    else:
        alt = (f"NeoBlender: Cycles-quality renders, {g:.1f}× faster across all {len(scenes)} scenes "
               f"(geometric mean). Four phones path-traced by NeoBlender, a strip of light sweeping across their backs.")
    out["hero"] = (f'<p align="center">\n  <img src="{IMG}/hero-{lang}.webp" width="100%" alt="{alt}">\n</p>')

    per = "；".join(f"{s[lang]} {fx(s['x'], 2)}" for s in scenes) if zh else \
        "; ".join(f"{s[lang]} {fx(s['x'], 2)}" for s in scenes)
    alt = (f"同画质对比 Blender Cycles，几何平均 {fx(g, 2)}。{per}。" if zh else
           f"Speed against Blender Cycles at equal image quality, geometric mean {fx(g, 2)}. {per}.")
    out["scoreboard"] = picture("scoreboard", lang, alt)

    alt = (f"{cmp_[lang]}：线左边 NeoBlender {cmp_['neo_s']:.1f} 秒，线右边 Cycles {cmp_['cycles_s']:.1f} 秒，画面一致。" if zh else
           f"{cmp_[lang]}: left of the line NeoBlender in {cmp_['neo_s']:.1f} s, right of it Cycles in "
           f"{cmp_['cycles_s']:.1f} s; the image is the same.")
    out["compare"] = f'<p align="center"><img src="{IMG}/compare-{lang}.jpg" width="100%" alt="{alt}"></p>'

    per = ("；".join(f"{h[lang]} {fx(h['x'], 2)}（Cycles {sec(h['cycles_s'])}，NeoBlender {sec(h['neo_s'])}）" for h in hi)
           if zh else "; ".join(f"{h[lang]} {fx(h['x'], 2)} (Cycles {sec(h['cycles_s'])}, NeoBlender {sec(h['neo_s'])})" for h in hi))
    out["records"] = picture("records", lang, per + ("。" if zh else "."))

    per = ("；".join(f"{s[lang]} NeoBlender {s['neo_s']:.2f} 秒，Cycles {s['cycles_s']:.2f} 秒" for s in ff["scenes"]) if zh else
           "; ".join(f"{s[lang]}: NeoBlender {s['neo_s']:.2f} s, Cycles {s['cycles_s']:.2f} s" for s in ff["scenes"]))
    tail = (f"。之后每次改动中位 {ed['median_ms']:.0f} ms 重新出图，{ed['count']} 次全部低于 {ed['under_ms']} ms。" if zh else
            f". Then each edit is back on screen in {ed['median_ms']:.0f} ms (median); all {ed['count']} edits under {ed['under_ms']} ms.")
    out["firstframe"] = picture("firstframe", lang, per + tail)

    if vid:
        v = vid[0]
        alt = (f"{v[lang]}：左 NeoBlender 整段 {sec(v['neo_s'])}，右 Cycles {sec(v['cycles_s'])}，同一画质。" if zh else
               f"{v[lang]}: NeoBlender (left) renders the whole clip in {sec(v['neo_s'])}, Cycles (right) in {sec(v['cycles_s'])}, at the same quality.")
        out["film"] = f'<p align="center"><img src="{IMG}/film-{lang}.webp" width="100%" alt="{alt}"></p>\n\n' + (f"整段路径追踪视频，同画质比 Cycles 快 **{fx(v['x'], 1)}**（{v[lang]}，{v['resolution']}）。" if zh else
                    f"A whole path-traced clip, **{fx(v['x'], 1)} faster than Cycles** at the same quality "
                    f"({v[lang]}, {v['resolution']}).")

    if zh:
        rows = ["| 场景 | 对 Cycles 同画质倍数 |", "|---|---:|"]
        rows += [f"| {s['zh']}（{s['detail_zh']}） | {fx(s['x'], 2)} |" for s in scenes]
        rows.append(f"| **几何平均** | **{fx(g, 2)}** |")
        rows.append("")
        rows.append(f"{suite['machine']['zh']}，{suite['engines']['zh']}，{suite['quality']['zh']}，"
                    f"{suite['resolution']}，同一个版本（{suite['build']}）。")
    else:
        rows = ["| Scene | Speed-up over Cycles at equal quality |", "|---|---:|"]
        rows += [f"| {s['en']} ({s['detail_en']}) | {fx(s['x'], 2)} |" for s in scenes]
        rows.append(f"| **Geometric mean** | **{fx(g, 2)}** |")
        rows.append("")
        rows.append(f"{suite['machine']['en']}, {suite['engines']['en']}, {suite['quality']['en']}, "
                    f"{suite['resolution']}, one build ({suite['build']}).")
    out["suite-table"] = "\n".join(rows)

    if zh:
        rows = ["| 场景 | 分辨率 | Cycles | NeoBlender | 倍数 |", "|---|---|---:|---:|---:|"]
    else:
        rows = ["| Scene | Resolution | Cycles | NeoBlender | Speed-up |", "|---|---|---:|---:|---:|"]
    for h in hi:
        rows.append(f"| {h[lang]} | {h['resolution']} | {sec(h['cycles_s'])} | {sec(h['neo_s'])} | **{fx(h['x'], 2)}** |")
    out["records-table"] = "\n".join(rows)

    lo = min(s["x"] for s in scenes)
    if zh:
        out["why-inline"] = (f"全套 {len(scenes)} 个场景每一项都更快，几何平均 {fx(g, 1)}（[见跑分](#跑分)）" if lo > 1 else
                             f"全套 {len(scenes)} 个场景几何平均 {fx(g, 1)}（[见跑分](#跑分)）")
    else:
        out["why-inline"] = (f"faster on all {len(scenes)} scenes of the suite, {fx(g, 1)} geometric mean ([benchmarks](#benchmarks))"
                             if lo > 1 else f"{fx(g, 1)} geometric mean over {len(scenes)} scenes ([benchmarks](#benchmarks))")
    return out


def fill(path, blk):
    text = open(path).read()
    for name, body in blk.items():
        pat = re.compile(rf"(<!-- results:{re.escape(name)} -->).*?(<!-- /results:{re.escape(name)} -->)", re.S)
        nl = "" if name.endswith("-inline") else "\n"
        text, n = pat.subn(lambda m: m.group(1) + nl + body + nl + m.group(2), text)
        if n == 0:
            print(f"{os.path.basename(path)}: no block '{name}'")
    open(path, "w").write(text)


def main():
    res = json.load(open(sys.argv[1]))
    root = sys.argv[2]
    fill(os.path.join(root, "README.md"), blocks(res, "en"))
    fill(os.path.join(root, "README.zh-CN.md"), blocks(res, "zh"))
    print("filled README.md, README.zh-CN.md")


if __name__ == "__main__":
    main()
