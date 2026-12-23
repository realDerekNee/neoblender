"""Machine-derived audit tables for the glass round. All labels map back to individual source frames."""

from glass_round import criteria, read, root
from glass_summary import featured
from sheets import label


def value(row, key, fmt=".3f", scale=1):
    return format(float(row[key]) * scale, fmt) if row.get(key) else "—"


def secs(row, key="first_ms"):
    return value(row, key, ".3f", 0.001)


def multiple(row, key="ratio"):
    return (value(row, key, ".2f") + "×") if row.get(key) else "—"


def md_table(lines, headers, rows):
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("|---|" + "---:|" * (len(headers) - 1))
    for r in rows:
        assert len(r) == len(headers)
        lines.append("| " + " | ".join(r) + " |")
    lines.append("")


def run():
    points = read(root / "quality.csv")
    profiles = read(root / "profile.csv")
    summary = read(root / "summary.csv")
    edges = read(root / "edge.csv")
    m = read(root / "matches.csv")
    window = read(root / "windowed.csv")

    def group(row, records):
        return [p for p in records if p["scene"] == row["scene"] and p["w"] == row["w"]]

    def at(row, kind):
        return next((p for p in group(row, summary) if p["policy"] == kind), {})

    def film(row):
        return next((p for p in group(row, points) if p["tag"] == row["tag"]), {})

    lines = [
        "# 逐帧验收记录",
        "",
        "原图的像素坐标、阈值、计时和标签规则见[测量方法](METHOD.md)。表内秒数均取首帧。— 表示缺少合格实测点。未通过的档位不计倍数。",
        "",
    ]
    for hd, title in [
        (False, "原分辨率，固定上一轮 Cycles 门槛"),
        (True, "1920 × 1080，最高已通过的整帧 Cycles 档"),
    ]:
        selected = [p for p in featured(summary) if (p["w"] == "1920") == hd]
        assert len(selected) == 4
        lines.extend([f"## {title}", ""])
        table = []
        for r in selected:
            n = r["scene"]
            row = [
                f"[{label[n]}]({n}-{r['w']}.png)" if r["tag"] else label[n],
                r["cap"] or "—",
                secs(r, "qualified_ms"),
                secs(r, "original_ms"),
                secs(r, "old_ms"),
                secs(r, "new_ms"),
                multiple(r),
                multiple(r, "gain_vs_original"),
                multiple(r, "gain_vs_previous"),
            ]
            table.append(row)
        md_table(
            lines,
            ["场景", "上限", "Cycles s", "原路径 s", "上轮 s", "本轮 s", "对 Cycles", "对原路径¹", "对上轮¹"],
            table,
        )
        lines.extend(
            [
                "¹ 对原路径与上轮是帧耗时之比。对 Cycles 采用五项全过的目标以及同样达到该目标的最快实测对照。",
                "",
            ]
        )
        hdr = ["场景", "Cy / Neo PSNR", "Δ PSNR", "Δ SSIM", "Δ 边缘", "Δ 主体", "Δ 反射或焦散"]
        table = []
        for r in selected:
            match = next((c for c in group(r, m) if c["tag"] == r["tag"] and c["cycles_cap"] == r["cap"]), {})
            if match:
                assert not match["misses"] and float(match["ratio_if_qualified"]) > 0
            table.append(
                [
                    label[r["scene"]],
                    value(r, "cy_psnr") + " / " + value(r, "new_psnr"),
                    *(value(match, "delta_" + k, "+.7f" if k == "ssim" else "+.4f") for k in criteria),
                ]
            )
        md_table(lines, hdr, table)
        lines.extend(
            [
                "上表为本轮减去对应档的 Cycles。下表为本轮减去上轮 Neo，仍以同一张固定 8192 图为参考。除 SSIM 外单位均为 dB。",
                "",
            ]
        )
        table = []
        for r in selected:
            strict = at(r, "protect" if hd else "old-tier")
            table.append(
                [
                    label[r["scene"]],
                    *(value(r, "vs_old_" + k, "+.7f" if k == "ssim" else "+.4f") for k in criteria),
                    f"[{strict['cap']} / {multiple(strict)}]({r['scene']}-{r['w']}-protected.png)"
                    if strict.get("ratio")
                    else "—",
                ]
            )
        md_table(
            lines,
            ["场景", "Δ PSNR", "Δ SSIM", "Δ 边缘", "Δ 主体", "Δ 反射或焦散", "五项无回退时的档位 / 倍数"],
            table,
        )
        table = []
        for r in selected:
            data = group(r, points)
            f = film(r)
            ctrl = next((p for p in data if p["role"] == "cycles" and p["cap"] == "8192"), None)
            if not ctrl:
                ctrl = next((p for p in data if p["role"] == "windowed"), None)
            if f and ctrl:
                a = [float(f[k]) - float(ctrl[k]) for k in criteria]
                table.append(
                    [
                        label[r["scene"]],
                        "相机分段" if ctrl["role"] == "windowed" else "整帧",
                        value(ctrl, "psnr"),
                        *[format(v, "+.7f" if i == 1 else "+.4f") for i, v in enumerate(a)],
                        str(sum(v >= 0 for v in a)) + "/5",
                    ]
                )
            else:
                table.append([label[r["scene"]]] + ["—"] * 8)
        lines.extend(
            [
                "**同一候选对自适应上限 8192 的差值**",
                "",
                "相机分段对照只检验画质，单独计算的窗口包含重复工作，不参与任何提速统计。",
                "",
            ]
        )
        md_table(
            lines,
            ["场景", "对照", "Cy PSNR", "Δ PSNR", "Δ SSIM", "Δ 边缘", "Δ 主体", "Δ 反射或焦散", "通过"],
            table,
        )
        for r in selected:
            if not r["tag"]:
                continue
            f = film(r)
            hd_tag = "沿用" if r["tag"] == r["old_tag"] else "候选"
            ctl = next(p for p in group(r, points) if p["role"] == "cycles" and p["cap"] == r["cap"])
            lines.append(
                f"- {label[r['scene']]} · {hd_tag} `{r['tag']}` · [固定参考](../../{f['ref']}) · [自适应](../../{ctl['png']}) · [本轮](../../{f['png']})"
            )
            if ctl["first_ms"] != r["qualified_ms"]:
                quicker = next(
                    p
                    for p in group(r, points)
                    if p["role"] == "cycles" and p["first_ms"] == r["qualified_ms"]
                )
                lines.append(
                    f"  - 图中目标帧为 {secs(ctl)} s。另有更快的 [Cycles 上限 {quicker['cap']}](../../{quicker['png']}) 也达到目标，按 {secs(quicker)} s 计时。"
                )
            if not hd:
                top = at(r, "matched")
                if top["cap"] != r["cap"]:
                    lines.append(
                        f"  - 另测[最高通过档]({r['scene']}-{r['w']}-highest.png) · 上限 {top['cap']}，{secs(top, 'qualified_ms')} s / {secs(top, 'new_ms')} s，{multiple(top)}，`{top['tag']}`。"
                    )
        lines.append("")
    lines.extend(
        [
            "## 更换采样种子",
            "",
            "保留同一构建、相机、分辨率、采样上限、阈值和 Cycles 对照。除种子 42 外各帧仅验证画质。显示本轮对门槛的差值，单位为 dB，SSIM 除外。水杯附加项列出原分辨率 11 项通过数，或 1080p 右端 / 全段亮带宽度差（px）。",
            "",
        ]
    )
    gates = {g["tag"]: g for g in read(root / "gate.csv")}
    widths = {(e["tag"], e["group"]): e for e in edges if e["side"] == "both"}
    detail = []
    for a in summary:
        if not a["ratio"] or a["policy"] not in ("same-tier", "matched", "verified"):
            continue
        if a["scene"] == "water" and a["policy"] != "verified":
            continue
        if a["scene"] != "water" and a["policy"] != "matched":
            continue
        tag = a["tag"]
        if not tag.endswith("-42-1"):
            continue
        variants = [f for f in group(a, points) if f["tag"] == tag[:-5] + f"-{f['seed']}-1"]
        if len(variants) < 2:
            continue
        for f in sorted(variants, key=lambda f: int(f["seed"])):
            d = next(t for t in group(f, m) if t["tag"] == f["tag"] and t["cycles_cap"] == a["cap"])
            status = "—"
            if f["scene"] == "water":
                if f["w"] == "640":
                    status = gates[f["tag"]]["passed"] + "/11"
                else:
                    status = " / ".join(
                        value(widths[f["tag"], g], "median_delta_width", "+.3f") for g in ("right9", "all")
                    )
            detail.append(
                [
                    f"{label[f['scene']]} {f['w']} · ≤ {a['cap']}",
                    f"[{f['seed']}](../../{f['png']})",
                    *(value(d, "delta_" + k, "+.7f" if k == "ssim" else "+.4f") for k in criteria),
                    status,
                ]
            )
    md_table(lines, ["场景与上限", "种子", "全图", "SSIM", "强边缘", "主体", "次区域", "水杯附加项"], detail)
    lines.extend(
        [
            "## 计时分解",
            "",
            "下面按构建、设置与分辨率列出所有通过完整性检查的测量，包含画质淘汰组。所有时间单位为毫秒。库创建可能与主线程等待重叠，OIDN 准备与追踪重叠。降噪列只列追踪后暴露的耗时。",
            "",
        ]
    )
    rows = []
    for r in sorted(profiles, key=lambda r: (r["scene"], int(r["w"]), r["tag"])):
        rows.append(
            [
                f"{label[r['scene']]} {r['w']} · `{r['tag']}`",
                *(
                    value(r, k, ".2f")
                    for k in (
                        "first_ms",
                        "cpu_bvh_ms",
                        "metal_AS_ms",
                        "metal_init_ms",
                        "metal_library_ms",
                        "eye_pso_ms",
                        "wf_pso_ms",
                        "photon_pre_ms",
                        "gpu_walk_ms",
                        "mean_spp",
                        "ns_per_sample",
                        "denoise_ms",
                    )
                ),
            ]
        )
    md_table(
        lines,
        [
            "场景与构建",
            "首帧",
            "BVH",
            "AS",
            "Metal 等待",
            "库",
            "眼路径管线",
            "波前管线",
            "光子准备",
            "合并追踪",
            "均值 spp",
            "ns/样本",
            "降噪",
        ],
        rows,
    )
    lines.extend(
        [
            "## 水杯 1080p 边缘",
            "",
            "原检查右端 9 个位置、全段 71 个位置。列中宽度差先对每条边求差再取中位数，正值表示变宽。峰值为右端比值，6 px 梯度投影覆盖全段。",
            "",
        ]
    )
    table = []
    edge_index = {(r["tag"], r["group"], r["side"]): r for r in edges}
    for e in edges:
        if e["group"] != "right9" or e["side"] != "both":
            continue
        f = e["tag"]
        table.append(
            [
                f"`{f}`",
                *[
                    value(edge_index[f, g, side], "median_delta_width", "+.4f")
                    for g, side in (
                        ("right9", "both"),
                        ("right9", "upper"),
                        ("right9", "lower"),
                        ("all", "both"),
                        ("other62", "both"),
                    )
                ],
                value(e, "median_abs_shift"),
                value(e, "peak_ratio", ".2%", 1),
                value(e, "contrast_6px", ".2%", 1),
            ]
        )
    md_table(
        lines,
        ["图像", "右端 Δ px", "上侧", "下侧", "全段 Δ px", "另 62 处", "右端位移", "峰值", "6 px 对比度"],
        table,
    )
    lines.extend(
        [
            "[全部质量分数](quality.csv) · [逐档判定](matches.csv) · [入选明细](summary.csv) · [计时原表](profile.csv) · [原分辨率水杯 11 项](gate.csv) · [亮带分组](edge.csv) · [逐条边宽](flanks.csv)"
            + (" · [相机分段](windowed.csv)" if window else "")
        ]
    )
    (root / "TABLES.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    run()
