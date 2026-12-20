"""Reconstruct the exact warm render nearest each published product median, offline."""

import csv
import json
import re
import sys
import zipfile
from pathlib import Path
from statistics import median

from paired_pacing import save
from physics_r2_report import FG, GOLD, MINT, PANEL, SOFT, canvas

CASES = {"phone_dark": "手机", "perfume_glass": "香水", "speaker_light": "音箱"}
LABELS = {
    "old": "原路径",
    "full": "优化 · 全图",
    "packed": "分区双预滤",
    "pilot": "选择性预滤",
}


def analyze(d):
    with (d / "speed.csv").open() as f:
        results = {(r["scene"], r["variant"]): r for r in csv.DictReader(f)}
    rows = []
    with zipfile.ZipFile(d / "evidence.zip") as z:
        assert json.loads(z.read("settings.json"))["common"]["NB_CORE_PACED"] == "1"
        for scene in CASES:
            cy = float(results[scene, "old"]["cycles_ms"])
            old = float(results[scene, "old"]["ms"])
            for mode in LABELS:
                actual = []
                for seed in (233, 9941, 365):
                    base = f"{mode}/{scene}_{seed}/"
                    rec = json.loads(z.read(base + "actual.json"))
                    assert rec["drift"] == 0 and rec["warm_ms"] == median(rec["ms"])
                    i = rec["ms"].index(rec["warm_ms"])
                    log = z.read(base + "gpu.log").decode().split("hb: metal wf")[1:]
                    assert len(log) == 4 and "batch 1, adapt 0.250" in log[i + 1]
                    gpu = float(re.search(r"gpu kernel\s+([.0-9]+) ms", log[i + 1])[1])
                    count = int(re.search(r"trace idle gaps=(\d+)", log[i + 1])[1])
                    actual.append(
                        (rec["ms"][i], seed, i + 1, gpu, count, rec["den"][i])
                    )
                total, seed, run, gpu, count, den = sorted(actual)[1]
                budget = count * 3
                remainder = total - gpu - den - budget
                assert total == float(results[scene, mode]["ms"]) and remainder >= 0
                rows.append(
                    {
                        "scene": scene,
                        "variant": mode,
                        "seed": seed,
                        "warm_run": run,
                        "total_ms": total,
                        "gpu_ms": gpu,
                        "oidn_ms": den,
                        "requested_pause_ms": budget,
                        "other_ms": remainder,
                        "cycles_ms": cy,
                        "cycles_tenth_ms": cy / 10,
                        "legacy_tenth_ms": old / 10,
                    }
                )
    save(d / "budget.csv", rows)
    return rows


def chart(d, rows):
    panel, draw, text = canvas(1960, 1552)
    text(50, 60, "单帧 10 倍预算   /   时间花在哪里", 39, FG, True)
    text(1910, 60, "768 × 432    ·    自适应    ·    M4 PRO", 24, MINT, True, "rm")
    text(
        50,
        120,
        "每条取整帧中位数对应的那一次渲染。所有图条使用同一毫秒刻度。金线表示同设置 Cycles Metal 时间的十分之一。",
        24,
        SOFT,
    )
    colors = [MINT, "#80a5ff", "#c295eb", "#506579"]
    fields = ["gpu_ms", "oidn_ms", "requested_pause_ms", "other_ms"]
    for j, title in enumerate(
        ["追踪 GPU 命令", "高质量 OIDN", "计划让出 GPU", "其他耗时"]
    ):
        draw.rounded_rectangle(
            (52 + 335 * j, 174, 76 + 335 * j, 198), radius=4, fill=colors[j]
        )
        text(90 + 335 * j, 186, title, 23, FG, True)
    text(1910, 186, "单位    ms", 22, SOFT, True, "rm")
    x0, scale = 284, 1.98
    for group, title in enumerate(CASES.values()):
        block = rows[group * 4 : group * 4 + 4]
        y = 246 + 389 * group
        draw.rounded_rectangle((28, y, 1932, y + 363), radius=19, fill=PANEL)
        budget = block[0]["cycles_tenth_ms"]
        text(55, y + 44, title, 30, FG, True)
        text(284, y + 44, f"Cycles   {budget * 10:.2f} ms", 23, SOFT, True)
        text(610, y + 44, f"目标   {budget:.2f} ms", 24, GOLD, True)
        for j, header in enumerate(["追踪", "降噪", "让出", "其他", "整帧"]):
            text(1380 + 127 * j, y + 44, header, 22, SOFT, True, "rm")
        for k in range(0, 501, 100):
            x = round(x0 + k * scale)
            draw.line((x, y + 77, x, y + 321), fill="#344553", width=1)
            text(x, y + 339, str(k), 17, SOFT, False, "mm")
        for i, r in enumerate(block):
            yy = y + 109 + i * 62
            text(56, yy, LABELS[r["variant"]], 23, FG, True)
            x = x0
            for k, c in zip(fields, colors):
                xx = x + r[k] * scale
                draw.rectangle((round(x), yy - 15, round(xx) - 1, yy + 15), fill=c)
                x = xx
            for j, key in enumerate(fields + ["total_ms"]):
                text(
                    1380 + 127 * j,
                    yy,
                    f"{r[key]:.1f}",
                    23,
                    FG if j == 4 else SOFT,
                    j == 4,
                    "rm",
                )
        x = round(x0 + budget * scale)
        draw.line((x, y + 78, x, y + 321), fill=GOLD, width=4)
    text(
        50,
        1444,
        "让出时间按日志次数 × 3 ms 估算。其他耗时包含 CPU 调度、同步、读回及等待差额。真实整帧时间包含所有等待。",
        22,
        SOFT,
    )
    text(
        50,
        1495,
        "仅用于定位开销。三款中仅音箱通过双种子和留出种子的线性检查。香水在选择性预滤档实际执行全图预滤。",
        22,
        GOLD,
    )
    panel.save(d / "budget.png")


if __name__ == "__main__":
    folder = Path(sys.argv[1]).resolve() / "round61"
    chart(folder, analyze(folder))
