"""Attribute measured command time to source rows, keeping reconstruction separate."""

import sys
from itertools import groupby
from pathlib import Path
from statistics import median

import numpy as np
from physics_r2_report import FG, GOLD, MINT, PANEL, SOFT, canvas, read
from PIL import Image
from trace_score161 import load, save
from trace_stripes167 import audit


def spans(n):
    stamp = audit(n)
    h = n["height"]
    stride = stamp["max_paths"] // n["width"] // n["sample_group"]
    assert h % stride == 0
    result = np.zeros((len(n["ms"]), h // stride, 2))
    for (j, group, phase), rows in groupby(n["timestamps"], key=lambda r: tuple(r[:3])):
        arr = list(rows)
        assert len(arr) == len(result[j])
        for i, r in enumerate(arr):
            assert r[-1] >= 0 and np.isfinite(r[-1])
            if i == len(arr) - 1:
                assert r[4] == "film"
            else:
                assert r[3] == i * stride * n["sample_group"]
            result[j, i, phase] += r[-1]
    np.testing.assert_allclose(
        result.sum(axis=(1, 2)), n["trace_ms"], atol=0.001, rtol=0
    )
    np.testing.assert_allclose(
        result[:, :, 1].sum(axis=1), n["resolve_ms"], atol=0.001, rtol=0
    )
    return stride, result[1:].mean(axis=0)


def timing(d):
    rows = read(d / "cases.csv")
    by = {}
    limits = []
    for r in rows:
        f = Path(r["file"]).parent
        n = load(f / "trace/result.json")
        stride, averages = spans(n)
        assert abs(averages.sum() - median(n["trace_ms"][1:])) < 0.001
        by[int(r["pair"]), r["arm"]] = averages
        limits.append(load(f / "limits.json"))
    assert len(by) == 12
    a, b = (np.stack([by[i, v] for i in range(6)]) for v in "AB")
    out = []
    for y in range(len(a[0])):
        z = {
            "first_row": y * stride,
            "end_exclusive": (y + 1) * stride,
            "includes_reconstruction": y == len(a[0]) - 1,
        }
        for phase, col in enumerate(["trace_shade", "visibility"]):
            for tag, t in zip(("A", "B", "B_minus_A"), (a, b, b - a), strict=True):
                z[f"{col}_{tag}"] = median(t[:, y, phase])
            z[col + "_pairs_faster"] = int((b[:, y, phase] < a[:, y, phase]).sum())
        out.append(z)
    save(d / "bands.csv", out)
    # Exclude the last visibility slice from row-localized claims.
    k = int(np.argmax(np.median(a[:, :, 0], axis=0)))
    s = out[k]
    pct = np.median(a[:, k, 0] / a.sum(axis=(1, 2))) * 100
    r = read(d / "native.csv")
    print(
        "peak source rows",
        k * stride,
        (k + 1) * stride,
        "share_gpu",
        round(pct, 2),
        "time",
        round(s["trace_shade_A"], 2),
        "dispatch",
        sum(t["dispatches"] for t in limits),
        "max",
        max(t["max_ms"] for t in limits),
    )
    print("A / B hot frame medians")
    for tag in ("A", "B"):
        times = [t for t in r if t["arm"] == tag and t["hot"] == "True"]
        print(
            tag,
            {
                k: round(median(float(v[k]) for v in times), 2)
                for k in [
                    "trace_wall",
                    "gpu_busy",
                    "gpu_other",
                    "gpu_resolve",
                    "handoff",
                    "post",
                    "trace_setup",
                ]
            },
        )
    return out, k, pct


def panel(d):
    tdata, k, pct = timing(d)
    img, draw, t = canvas(2184, 1066)
    spring = d.name == "round163"
    label = "Spring" if spring else "Junk Shop"
    t(38, 50, label + "   /   完整画幅里的 GPU 耗时", 38, FG, True)
    t(
        2140,
        50,
        "每条 30 行    ·    每组取两张热帧均值，再取六组中位",
        23,
        SOFT,
        False,
        "rm",
    )
    paths = sorted(
        (r for r in read(d / "cases.csv") if r["arm"] == "A"),
        key=lambda x: int(x["pair"]),
    )
    pic = Image.open(Path(paths[0]["file"]).with_suffix(".png")).convert("RGB")
    sy = 20
    w = round(pic.width / pic.height * 720)
    top = 188
    t(
        38,
        127,
        f"对照 A    ·    种子 {paths[0]['seed']}    /    标出最耗时的追踪行段",
        26,
        FG,
        True,
    )
    img.paste(pic.resize((w, 720), Image.Resampling.LANCZOS), (38, top))
    stride = tdata[0]["end_exclusive"]
    assert len(tdata) == 36 and stride == 30 and pic.height == 1080
    draw.rectangle(
        (38, top + k * sy, 38 + w - 1, top + (k + 1) * sy - 1), outline=GOLD, width=3
    )
    scale = max(v[f"trace_shade_{a}"] for v in tdata for a in "AB")
    x = 1548
    t(x, 121, "求交和着色合计，毫秒", 24, FG, True)
    t(x, 158, "A 关闭", 20, SOFT, True)
    t(x + 113, 158, "B 开启", 20, MINT, True)
    t(2140, 158, f"{scale:.1f}", 21, SOFT, False, "rm")
    for j, v in enumerate(tdata):
        y = top + j * sy
        if not j % 2:
            draw.rectangle((x, y, 2140, y + sy - 1), fill=PANEL)
        for off, c, a in ((1, SOFT, "A"), (10, MINT, "B")):
            width = round(v["trace_shade_" + a] / scale * 590)
            draw.rectangle((x, y + off, x + width, y + off + 6), fill=c)
    v = tdata[k]
    t(
        38,
        962,
        f"第 {v['first_row']}–{v['end_exclusive'] - 1} 行    ·    A 的追踪与着色用时 {v['trace_shade_A']:.1f} ms，占整帧 GPU 执行时间 {pct:.1f}%。",
        26,
        GOLD,
        True,
    )
    t(
        38,
        1019,
        "按相机发射行统计，从 0 起算。右图只画主追踪命令。延迟可见性与重建另计。左图为处理后的整帧，标线指示同一画幅位置。",
        22,
        SOFT,
    )
    img.save(d / "spans.png")


if __name__ == "__main__":
    d = Path(sys.argv[1]).resolve() / f"round{int(sys.argv[2])}"
    panel(d)
