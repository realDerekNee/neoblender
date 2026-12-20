"""Collect the pre-registered panels and attach a self-contained standard-library check."""

import sys
from pathlib import Path
from statistics import median
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from paired_pacing import save
from physics_r2_report import FG, GOLD, MINT, SOFT, canvas
from product_linear import digest, image
from trace_halo import LENS
from trace_nine_check import EXPERIMENTS, PANELS, PHONE, PROFILE, REFERENCES, check
from trace_plate import diagnostic, plate
from trace_portable import SEEDS, errors, rows, sums
from trace_six import references


def timing(out, info, frames):
    samples = [r for r in info if r["mode"] == PROFILE]
    lo = min(75, int(min(min(frames[int(r["seed"])]) for r in samples) // 5) * 5 - 5)
    hi = max(105, int(max(r["max_ms"] for r in samples) // 5) * 5 + 5)
    img, draw, txt = canvas(1740, 1128)
    txt(35, 55, "手机    /    9 颗种子，27 次热帧", 39, FG, True)
    txt(
        1700,
        55,
        "Neo   80 上限    ·    Cycles Metal   128 上限    ·    1280 × 720",
        23,
        SOFT,
        anchor="rm",
    )

    def x(v):
        return 315 + (v - lo) * 720 / (hi - lo)

    for v in range(lo, hi + 1, 5):
        draw.line((x(v), 157, x(v), 994), fill="#304150", width=2)
        txt(x(v) + 15, 126, str(v), 20, SOFT, anchor="rm")
    draw.line((x(100.7), 153, x(100.7), 995), fill=GOLD, width=3)
    columns = [
        (1112, "中位 ms"),
        (1262, "最慢 ms"),
        (1418, "线性误差"),
        (1580, "中位倍数"),
    ]
    for u, t in [(31, "分组"), (183, "种子"), *columns]:
        txt(u, 126, t, 21, SOFT)
    for i, r in enumerate(samples):
        y = 200 + 92 * i
        if i % 3 == 0:
            txt(30, y, ["超时回归", "初始三颗", "独立验证"][i // 3], 23, FG, True)
            if i:
                draw.line((32, y - 46, 1700, y - 46), fill="#557283", width=2)
        txt(183, y, str(r["seed"]), 27, FG)
        values = sorted(frames[int(r["seed"])])
        draw.line((x(values[0]), y, x(values[-1]), y), fill=SOFT, width=2)
        for j, t in enumerate(values):
            u = x(t)
            v = y + 10 * (j - 1)
            draw.ellipse(
                (u - 10, v - 10, u + 10, v + 10),
                fill=MINT if t <= 100.7 else GOLD,
                outline="#0d1622",
                width=2,
            )
        for (u, _), k in zip(columns, ["ms", "max_ms", "linear", "ratio"], strict=True):
            val = r[k]
            label = (
                "未通过"
                if val == ""
                else f"{val:.2f}" + {"linear": "%", "ratio": "×"}.get(k, "")
            )
            color = (MINT if val <= 100.7 else GOLD) if k == "max_ms" else FG
            txt(u, y, label, 25, color, True)
    txt(
        33,
        1040,
        "每点为一次整帧计时，金色竖线表示固定时限 100.7 ms。右侧按同颗 Cycles 和 Neo 的三次中位数相除。",
        22,
        SOFT,
    )
    txt(
        33,
        1081,
        "计入追踪、主动让出、降噪、读回与显示。每端排除一次预热以及写盘时间。",
        22,
        SOFT,
    )
    img.save(out / "nine.png")


def collect(root):
    out = root / "round116"
    refs = list(references(root, REFERENCES))
    average = np.mean([r[3][LENS] for r in refs], axis=0)
    mask = plate(average)
    info = []
    checks = []
    patches = []
    frames = {}
    for n in PANELS:
        d = root / f"round{n}"
        ledger = rows(d, "hot.csv")
        for m in EXPERIMENTS:
            (status,) = [r for r in rows(d, "speed.csv") if r["mode"] == m]
            for s in SEEDS[n]:
                (row,) = [
                    r
                    for r in rows(d, "seed.csv")
                    if r["mode"] == m and int(r["seed"]) == s
                ]
                hot = [
                    float(r["ms"])
                    for r in ledger
                    if r["mode"] == m and int(r["seed"]) == s
                ]
                if m == PROFILE:
                    frames[s] = hot
                assert len(hot) == 3
                path = d / PHONE / f"{m}_{s}" / "linear.f32"
                assert digest(path) == row["hash"]
                a = image(path, 1280, 720).astype(float)
                patches.append(diagnostic(a[LENS], average, mask, s, m))
                results = []
                for batch, seed, h, ref in refs:
                    data = sums(a, ref)
                    e, q = errors(data)
                    results.append(
                        {
                            "round": n,
                            "mode": m,
                            "seed": s,
                            "ref_round": batch,
                            "ref_seed": seed,
                            "energy": e,
                            "linear": q,
                            "ok": abs(e) <= 2 and q <= 6,
                            "total": data[0],
                            "target": data[1],
                            "squared_error": data[2],
                            "power": data[3],
                            "hash": row["hash"],
                            "reference_hash": h,
                        }
                    )
                checks.extend(results)
                cy = float(row["cy_ms"])
                valid = status["qualified"] == "True"
                info.append(
                    {
                        "round": n,
                        "mode": m,
                        "seed": s,
                        "ms": median(hot),
                        "max_ms": max(hot),
                        "hits": sum(t <= 100.7 for t in hot),
                        "cy_ms": cy,
                        "ratio": cy / median(hot) if valid else "",
                        "slow_ratio": cy / max(hot) if valid else "",
                        "width": int(row["width"]),
                        "trace": float(row["trace_ms"]),
                        "den": float(row["denoise_ms"]),
                        "other": float(row["other_ms"]),
                        "linear": float(row["raw_pct"]),
                        "energy": float(row["bias_pct"]),
                        "anchors": sum(r["ok"] for r in results),
                        "max_linear": max(r["linear"] for r in results),
                        "max_energy": max(abs(r["energy"]) for r in results),
                    }
                )
    assert len(info) == 27 and len(checks) == 567
    save(out / "nine.csv", info)
    save(out / "pairs.csv", checks)
    save(out / "plate21.csv", patches)
    timing(out, info, frames)


def export(root):
    out = root / "round116"
    check(root)
    with ZipFile(out / "nine.zip", "w", ZIP_DEFLATED, compresslevel=4) as z:
        for name in ("trace_portable.py", "trace_nine_check.py"):
            z.write(Path(__file__).with_name(name), name)
        z.writestr(
            "README.md",
            """# 第 114–116 轮离线复核

解压后执行 `python3 trace_nine_check.py`。需要 Python 3.10 及以上，仅用标准库。核查三组同一份二进制、参数、原始时间和设备回执、逐颗及均值图误差、27 次热帧及每档 9×21 组交叉的标量统计。三组共享同一次 FIFO 回执，持锁时间只计一次。主选 ref80e085，另外两档作对照。21 张参考中只有本批同颗计时用于速度计算，历史计时不参与定价。

图像数据采用线性 RGB 总和、平方误差与参考平方和及哈希，未收录完整浮点图。该工具检验报表与记录的一致性。原始线性图留在 Mac 工作区。
""",
        )
        for n in PANELS:
            with ZipFile(root / f"round{n}" / "replay.zip") as p:
                for path in p.namelist():
                    if path.startswith(f"round{n}/") and ".." not in Path(path).parts:
                        z.writestr(path, p.read(path))
        for n in REFERENCES:
            for name in ("plan.json", "actual.json"):
                path = Path(f"round{n}/cycles") / name
                z.write(root / path, str(path))
        for f in ("nine.csv", "pairs.csv", "plate21.csv"):
            z.write(out / f, "round116/" + f)


if __name__ == "__main__":
    func = {"collect": collect, "export": export}[sys.argv[2]]
    func(Path(sys.argv[1]))
