#!/usr/bin/env python3
"""Write the numbers from results.json into README.md and README.zh-CN.md.

usage: fill_readme.py <results.json> <repo root>

Only the text between `<!-- results:NAME -->` and `<!-- /results:NAME -->` is replaced; everything else in
the READMEs is hand-written. A block whose data is gone (not measured on the final build) is emptied.
Names ending in -inline are written without line breaks (they sit inside a table cell).
"""
import os
import re
import sys

from results_lib import geomean, load

IMG = "docs/images/readme"
BLOCKS = ("hero", "scoreboard", "compare", "records", "firstframe", "film", "suite-table", "records-table",
          "records-note", "why-inline")


def fx(x, nd=1):
    return f"{x:.{nd}f}×"


def sec(v):
    if v < 2:
        return f"{v * 1000:,.0f} ms"
    return f"{v:.1f} s" if v < 100 else f"{v:.0f} s"


def picture(name, lang, alt, ext="svg"):
    return (f'<picture>\n'
            f'  <source media="(prefers-color-scheme: dark)" srcset="{IMG}/{name}-{lang}-dark.{ext}">\n'
            f'  <img src="{IMG}/{name}-{lang}-light.{ext}" width="100%" alt="{alt}">\n'
            f'</picture>')


def blocks(res, lang):
    zh = lang == "zh"
    sep = "；" if zh else "; "
    end = "。" if zh else "."
    suite = res["suite"]
    scenes = sorted(suite["scenes"], key=lambda s: -s["x"])
    g = geomean([s["x"] for s in scenes])
    hi = res["highlights"]["items"]
    ff = res["first_frame"]
    cmp_ = res["compare"]
    vid = res["video"]["items"]
    out = {name: "" for name in BLOCKS}

    if g >= 1:
        alt = (f"NeoBlender：Cycles 画质，全套 {len(scenes)} 个场景几何平均快 {g:.1f} 倍。四台手机由 NeoBlender 路径追踪，一道光扫过机身。"
               if zh else f"NeoBlender: Cycles quality, {g:.1f}× faster across all {len(scenes)} scenes (geometric mean). "
                          f"Four phones path-traced by NeoBlender, a strip of light sweeping across their backs.")
    else:
        alt = ("NeoBlender：Cycles 画质。四台手机由 NeoBlender 路径追踪。" if zh else
               "NeoBlender: Cycles quality. Four phones path-traced by NeoBlender.")
    out["hero"] = f'<p align="center">\n  <img src="{IMG}/hero-{lang}.webp" width="100%" alt="{alt}">\n</p>'

    per = sep.join(f"{s[lang]} {fx(s['x'], 2)}" for s in scenes)
    alt = (f"同画质对比 Blender Cycles，几何平均 {fx(g, 2)}。{per}。" if zh else
           f"Against Blender Cycles at equal image quality, geometric mean {fx(g, 2)}. {per}.")
    out["scoreboard"] = picture("scoreboard", lang, alt)

    if cmp_:
        alt = (f"{cmp_[lang]}：线左边 NeoBlender {sec(cmp_['neo_s'])}，线右边 Cycles {sec(cmp_['cycles_s'])}，画面一致。" if zh else
               f"{cmp_[lang]}: left of the line NeoBlender in {sec(cmp_['neo_s'])}, right of it Cycles in "
               f"{sec(cmp_['cycles_s'])}; the image is the same.")
        out["compare"] = f'<p align="center"><img src="{IMG}/compare-{lang}.jpg" width="100%" alt="{alt}"></p>'

    if hi:
        per = sep.join(f"{h[lang]} {fx(h['x'], 2)}（Cycles {sec(h['cycles_s'])}，NeoBlender {sec(h['neo_s'])}）" if zh else
                       f"{h[lang]} {fx(h['x'], 2)} (Cycles {sec(h['cycles_s'])}, NeoBlender {sec(h['neo_s'])})" for h in hi)
        out["records"] = picture("records", lang, ("单项纪录：" if zh else "Single-scene records: ") + per + end, "jpg")
        if zh:
            rows = ["| 场景 | 分辨率 | Cycles | NeoBlender | 倍数 | 同画质检查 |", "|---|---|---:|---:|---:|---|"]
        else:
            rows = ["| Scene | Resolution | Cycles | NeoBlender | Speed-up | Equal-quality check |",
                    "|---|---|---:|---:|---:|---|"]
        rows += [f"| {h[lang]} | {h['resolution']} | {sec(h['cycles_s'])} | {sec(h['neo_s'])} | **{fx(h['x'], 2)}** | "
                 f"{h['gate_' + lang]} |" for h in hi]
        out["records-table"] = "\n".join(rows)
        out["records-note"] = ("每一项都在同一台机器上和 Cycles 实测计时，过了同画质检查才算数。" if zh else
                               "Each record is timed against Cycles on the same machine and counts only with its "
                               "equal-quality check passed.")

    if ff:
        ed = ff.get("edits")
        per = sep.join(f"{s[lang]} NeoBlender {s['neo_s']:.2f} 秒，Cycles {s['cycles_s']:.2f} 秒" if zh else
                       f"{s[lang]}: NeoBlender {s['neo_s']:.2f} s, Cycles {s['cycles_s']:.2f} s" for s in ff["scenes"])
        tail = ""
        if ed:
            tail = (f"。之后每次改动中位 {ed['median_ms']:.0f} ms 重新出图，{ed['count']} 次全部低于 {ed['under_ms']} ms" if zh else
                    f". Then each edit is back on screen in {ed['median_ms']:.0f} ms (median); all {ed['count']} edits "
                    f"under {ed['under_ms']} ms")
        out["firstframe"] = picture("firstframe", lang, per + tail + end)

    if vid:
        v = vid[0]
        alt = (f"{v[lang]}：左 NeoBlender 整段 {sec(v['neo_s'])}，右 Cycles {sec(v['cycles_s'])}，同画质快 {fx(v['x'])}。" if zh else
               f"{v[lang]}: NeoBlender (left) renders the whole clip in {sec(v['neo_s'])}, Cycles (right) in "
               f"{sec(v['cycles_s'])}: {fx(v['x'])} faster at the same quality.")
        out["film"] = f'<p align="center"><img src="{IMG}/film-{lang}.webp" width="100%" alt="{alt}"></p>'

    if zh:
        rows = ["| 场景 | Cycles | NeoBlender | 对 Cycles 同画质倍数 |", "|---|---:|---:|---:|"]
    else:
        rows = ["| Scene | Cycles | NeoBlender | Speed-up over Cycles at equal quality |", "|---|---:|---:|---:|"]
    for s in scenes:
        tag = ("，没调过" if zh else ", untuned") if s.get("untuned") else ""
        name = f"{s[lang]}（{s['detail_zh']}{tag}）" if zh else f"{s[lang]} ({s['detail_en']}{tag})"
        c = sec(s["cycles_s"]) if s.get("cycles_s") else "—"
        n = sec(s["neo_s"]) if s.get("neo_s") else "—"
        rows.append(f"| {name} | {c} | {n} | {fx(s['x'], 2)} |")
    rows.append(f"| **{'几何平均' if zh else 'Geometric mean'}** | | | **{fx(g, 2)}** |")
    rows.append("")
    build = suite.get("build", "")
    if zh:
        rows.append(f"{suite['machine']['zh']}，{suite['engines']['zh']}"
                    + (f"，{suite['quality']['zh']}" if suite.get("quality") else "") + f"，同一个版本（{build}）。")
    else:
        rows.append(f"{suite['machine']['en']}, {suite['engines']['en']}"
                    + (f", {suite['quality']['en']}" if suite.get("quality") else "") + f", one build ({build}).")
    out["suite-table"] = "\n".join(rows)

    lo = min(s["x"] for s in scenes)
    if zh:
        out["why-inline"] = (f"全套 {len(scenes)} 个场景每一项都更快，几何平均 {fx(g, 1)}（[见跑分](#跑分)）" if lo > 1 else
                             f"全套 {len(scenes)} 个场景几何平均 {fx(g, 1)}（[见跑分](#跑分)）")
    else:
        out["why-inline"] = (f"faster on all {len(scenes)} scenes of the suite, {fx(g, 1)} geometric mean "
                             f"([benchmarks](#benchmarks))" if lo > 1 else
                             f"{fx(g, 1)} geometric mean over {len(scenes)} scenes ([benchmarks](#benchmarks))")
    return out


def fill(path, blk):
    text = open(path).read()
    for name, body in blk.items():
        pat = re.compile(rf"(<!-- results:{re.escape(name)} -->).*?(<!-- /results:{re.escape(name)} -->)", re.S)
        nl = "" if name.endswith("-inline") else "\n"
        filler = (nl + body + nl) if body else nl
        text, n = pat.subn(lambda m: m.group(1) + filler + m.group(2), text)
        if n == 0:
            print(f"{os.path.basename(path)}: no block '{name}'", file=sys.stderr)
    open(path, "w").write(text)


def main():
    res = load(sys.argv[1], quiet=True)
    root = sys.argv[2]
    fill(os.path.join(root, "README.md"), blocks(res, "en"))
    fill(os.path.join(root, "README.zh-CN.md"), blocks(res, "zh"))
    print("filled README.md, README.zh-CN.md")


if __name__ == "__main__":
    main()
