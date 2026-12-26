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
          "records-note", "why-inline", "scene-credits")


def fx(x, nd=1):
    return f"{x:.{nd}f}×"


def sec(v):
    if v < 2:
        return f"{v * 1000:,.0f} ms"
    return f"{v:.1f} s" if v < 100 else f"{v:.0f} s"


def md_links(text):
    """[label](url) -> <a href> for text that sits inside an HTML block."""
    return re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', text)


def picture(name, lang, alt, ext="svg"):
    return (f'<picture>\n'
            f'  <source media="(prefers-color-scheme: dark)" srcset="{IMG}/{name}-{lang}-dark.{ext}">\n'
            f'  <img src="{IMG}/{name}-{lang}-light.{ext}" width="100%" alt="{alt}">\n'
            f'</picture>')


def blocks(res, lang):
    zh = lang == "zh"
    sep = "、" if zh else ", "
    end = "。" if zh else "."
    suite = res["suite"]
    passed = sorted([s for s in suite["scenes"] if s["x"] is not None], key=lambda s: -s["x"])
    failed = [s for s in suite["scenes"] if s["x"] is None]
    scenes = passed + failed
    k = sum(1 for s in passed if s["x"] > 1.0)
    g = geomean([s["x"] for s in passed]) if (suite.get("publish_geomean", True) and not failed) else None
    hi = res["highlights"]["items"]
    ff = res["first_frame"]
    cmp_ = res["compare"]
    vid = res["video"]["items"]
    out = {name: "" for name in BLOCKS}

    top = max(s["x"] for s in passed)
    split = res["hero"]["kind"] == "split"
    alt = (f"NeoBlender 在本次测试中最快的场景达到 Cycles 的 {top:.1f} 倍速度。" if zh else
           f"NeoBlender ran at {top:.1f}× Cycles speed on the fastest scene in this test.")
    if split:
        neo, cyc = sec(cmp_["neo_s"]), sec(cmp_["cycles_s"])
        alt += (f"{cmp_[lang]}，左侧 NeoBlender 用时 {neo}，右侧 Cycles 用时 {cyc}。" if zh else
                f" {cmp_[lang]}. NeoBlender on the left took {neo}, Cycles on the right took {cyc}.")
    out["hero"] = f'<p align="center">\n  <img src="{IMG}/hero-{lang}.jpg" width="100%" alt="{alt}">\n</p>'
    if split:
        note = suite.get("timing_note", {}).get(lang) or (
            "计时结束后，横幅两侧使用了相同的降噪处理。" if zh else
            "We applied the same denoising to both sides after timing.")
        link = "查看降噪前的对比" if zh else "View before denoising"
        out["hero"] += f'\n\n<p align="center">{note} <a href="{IMG}/compare-{lang}.jpg">{link}</a></p>'

    per = sep.join(f"{s[lang]} {fx(s['x'], 2)}" if s["x"] is not None else f"{s[lang]}：{s['reason_zh']}" if zh
                   else f"{s[lang]} {fx(s['x'], 2)}" if s["x"] is not None else f"{s[lang]}: {s['reason_en']}" for s in scenes)
    if suite.get("show_failed") is False:
        head = "同画质，比 Blender Cycles 快" if zh else "Faster than Blender Cycles at equal image quality"
    else:
        head = (f"{len(scenes)} 个场景中 {k} 个同画质快过 Blender Cycles" if zh else
                f"Faster than Blender Cycles at equal image quality on {k} of {len(scenes)} scenes")
    if g:
        head += f"，几何平均 {fx(g, 2)}" if zh else f", geometric mean {fx(g, 2)}"
    alt = f"{head}。{per}。" if zh else f"{head}. {per}."
    out["scoreboard"] = picture("scoreboard", lang, alt)

    if cmp_ and not split:
        alt = (f"{cmp_[lang]}：线左边 NeoBlender {sec(cmp_['neo_s'])}，线右边 Cycles {sec(cmp_['cycles_s'])}，画面一致。" if zh else
               f"{cmp_[lang]}: left of the line NeoBlender in {sec(cmp_['neo_s'])}, right of it Cycles in "
               f"{sec(cmp_['cycles_s'])}; the image is the same.")
        out["compare"] = f'<p align="center"><img src="{IMG}/compare-{lang}.jpg" width="100%" alt="{alt}"></p>'
        if cmp_.get("credit_" + lang):
            out["compare"] += "\n\n" + f'<p align="center">{md_links(cmp_["credit_" + lang])}</p>'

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

    label = "同画质倍数" if zh else "Speed-up at equal quality"
    if failed:
        label += "，或没过的原因" if zh else ", or why not"
    rows = [f"| {'场景' if zh else 'Scene'} | Cycles | NeoBlender | {label} |", "|---|---:|---:|---|"]
    for s in scenes:
        tag = ("，没调过" if zh else ", untuned") if s.get("untuned") else ""
        name = f"{s[lang]}（{s['detail_zh']}{tag}）" if zh else f"{s[lang]} ({s['detail_en']}{tag})"
        c = sec(s["cycles_s"]) if s.get("cycles_s") else "—"
        n = sec(s["neo_s"]) if s.get("neo_s") else "—"
        verdict = f"**{fx(s['x'], 2)}**" if s["x"] is not None else s["reason_" + lang]
        rows.append(f"| {name} | {c} | {n} | {verdict} |")
    if g:
        rows.append(f"| **{'几何平均' if zh else 'Geometric mean'}** | | | **{fx(g, 2)}** |")
    rows.append("")
    fb = res.get("final_build") or {}
    ver = f"{fb.get('name', '')} `{fb.get('commit') or suite.get('build', '')}`".strip()
    if zh:
        rows.append(f"**机器**：{suite['machine']['zh']}。**引擎**：{suite['engines']['zh']}。**同画质门槛**：{suite['quality']['zh']}。"
                    f"**版本**：{ver}（`{fb.get('branch', '')}`），所有场景同机同批。")
    else:
        rows.append(f"**Machine**: {suite['machine']['en']}. **Engines**: {suite['engines']['en']}. "
                    f"**Equal-quality bar**: {suite['quality']['en']}. **Build**: {ver} (`{fb.get('branch', '')}`), "
                    f"every scene on the same machine in the same batch.")
    out["suite-table"] = "\n".join(rows)

    credited = [s for s in scenes if s.get("license")]
    if credited:
        rows = ["**场景来源与授权**" if zh else "**Scene credits and licences**", ""]
        for s in credited:
            src = s["credit_source"]
            src_md = f"[出处]({src})" if zh and src.startswith("http") else f"[source]({src})" if src.startswith("http") else src
            lic = f"[{s['license']}]({s['license_url']})" if s.get("license_url") else s["license"]
            rows.append(f"- {s[lang]}：{s['credit_zh']}，{lic}，{src_md}" if zh else
                        f"- {s[lang]}: {s['credit_en']}, {lic}, {src_md}")
        rows.append("")
        if split:
            rows.append("横幅将 Spring 同一帧的两张渲染图裁切、降噪、拼接并加上标注。画质评测使用降噪前的输出。" if zh else
                        "We cropped, denoised, combined and labelled two renders of the same Spring frame for the banner. "
                        "We measured image quality before this processing.")
        out["scene-credits"] = "\n".join(rows)
    lo = min(s["x"] for s in passed)
    if suite.get("show_failed") is False:
        out["why-inline"] = (f"同画质最高快 {fx(top, 1)}（[见跑分](#跑分)）" if zh else
                             f"up to {fx(top, 1)} faster at equal quality ([benchmarks](#benchmarks))")
        return out
    if failed:
        out["why-inline"] = (f"{len(scenes)} 个场景中 {k} 个同画质更快（[见跑分](#跑分)）" if zh else
                             f"faster at equal quality on {k} of {len(scenes)} scenes ([benchmarks](#benchmarks))")
        return out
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
