"""Per-switch held quality, including negative controls and incompatible outputs."""

import sys
from pathlib import Path
from statistics import median

from physics_r2_report import read
from trace_general import PRODUCTS
from trace_kernel_ledger import ALL
from trace_matrix import LABELS, NAMES


def summary(root):
    dest = root / "round160"
    costs = read(dest / "all-impacts.csv")
    held = read(dest / "held-quality.csv")
    gpu = read(dest / "kernel-pairs.csv")
    assert len(costs) == len(gpu)
    head = [
        "| 轮次与开关 | " + " | ".join(NAMES.values()) + " |",
        "|---|" + "---:|" * len(NAMES),
    ]
    qual = head.copy()
    hardware = head.copy()
    for n in ALL:
        for mode, label in LABELS.items():
            name = f"{n} · {label}"
            rows = [r for r in costs if r["mode"] == mode and int(r["round"]) == n]
            if not rows:
                continue
            qa = [name]
            hw = [name]
            for k in NAMES:
                subset = [r for r in rows if r["scene"] == k]
                if (
                    not subset
                    or not all(r["display_valid"] == "True" for r in subset)
                    or not all(r["applicable"] == "True" for r in subset)
                ):
                    tag = (
                        "缺测"
                        if not subset
                        else "导出不符"
                        if any(r["display_valid"] != "True" for r in subset)
                        else "未触发"
                    )
                    qa.append(tag)
                    hw.append(tag)
                    continue
                cand = [
                    q
                    for q in held
                    if int(q["round"]) == n and q["scene"] == k and q["mode"] == mode
                ]
                clocks = [
                    q
                    for q in gpu
                    if int(q["round"]) == n and q["scene"] == k and q["mode"] == mode
                ]
                assert len(clocks) == len(subset)
                diff = median(float(r["delta_gpu"]) for r in clocks)
                per_sample = median(float(r["delta_gpu_ns_per_sample"]) for r in clocks)
                suffix = "" if all(r["same_samples"] == "True" for r in clocks) else "‡"
                mark = (
                    ""
                    if all(r["control_consistent"] == "True" for r in subset)
                    else "!"
                )
                hw.append(f"{diff:+.2f} / {per_sample:+.2f}" + suffix + mark)
                if k in ("spring", "junk"):
                    qa.append(f"Δ {max(float(r['error']) for r in subset):.3f}" + mark)
                    continue
                assert len(cand) == len(subset) and all(
                    q["display_valid"] == "True" for q in cand
                )
                ok = sum(int(q["passed"]) for q in cand)
                count = sum(int(q["count"]) for q in cand)
                err = max(float(q["max_linear"]) for q in cand)
                cell = f"{ok}/{count} · {err:.2f}"
                if k == PRODUCTS[1]:
                    cell += " · " + (
                        "过" if all(q["local"] == "True" for q in cand) else "失"
                    )
                qa.append(cell + mark)
            qual.append("| " + " | ".join(qa) + " |")
            hardware.append("| " + " | ".join(hw) + " |")
    body = [
        "# 独立图像与局部检验",
        "",
        "四个主要场景列出通过对数及最大线性误差（%）。能量偏差绝对值 ≤2%，线性误差 ≤6%。手机对九张、香水对三张同机实测 Cycles Metal 128，教室和 Monster 对同尺寸三张 Cycles CPU 128。生产场景低采样仅检查优化本身。第 158 轮生产场景使用三颗新内核种子交叉比较，其他格为单种子。",
        "",
        "香水的过或失额外检查对三张 8192 的区域均值、4 × 4 分块、矩形边对比、倒影断点、线宽与起伏。有原始缓冲时还要保住其均值。Δ 是两份缩减景相对该轮首次空对照的最大线性变化（%），没有独立参考。! 标记两端空对照图发生变化。",
        "",
        *qual,
        "",
        "## GPU 工作与相机样本",
        "",
        "每格前一项是追踪内核变化（ms），后一项是单相机样本的平均 GPU 成本变化（ns）。负为节省。自适应按各检查点剩余活跃像素数和采样区间计数，固定采样为像素数乘以 spp。‡ 表示样本总数与至少一端对照不同。相机样本包含多次求交、着色、阴影与路径终止，不能当作一次反弹。",
        "",
        *hardware,
        "",
        "[逐项 GPU 记录](kernel-pairs.csv) · [逐项独立画质](held-quality.csv) · [各参考逐张比较](held-pairs.csv)",
    ]
    (dest / "quality-by-change.md").write_text("\n".join(body) + "\n")


if __name__ == "__main__":
    summary(Path(sys.argv[1]).resolve())
