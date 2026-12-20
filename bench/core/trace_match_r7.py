"""Cross all nine reference saves and compare matching pre/post ports under one lease."""

import hashlib
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from paired_pacing import save
from physics_r2_report import FG, GOLD, MINT, SOFT, canvas, read
from PIL import Image
from product_linear import image
from trace_agx_check import build
from trace_agx_sheet import convert
from trace_closeup import stat
from trace_halo import PATCH


def slot(root, n=121):
    d = root / f"round{n}"
    s = "37447"
    names = ["Cycles", "ref80e085", "refSlot85"]
    paths = [
        d / f"cycles/phone_dark_{s}.f32",
        *(d / f"phone_dark/{k}_{s}/linear.f32" for k in names[1:]),
    ]
    vals = [image(f, 1280, 720).astype(float) for f in paths]
    box = (542, 145, 590, 193)
    panel, draw, txt = canvas(1536, 854)
    txt(32, 48, "37447    /    两镜头之间的窄面", 36, FG, True)
    txt(
        1504,
        48,
        "R8 双版同批    ·    Cycles 历史图"
        if n == 145
        else "同次 Metal 实测    ·    48 × 48 像素局部",
        22,
        SOFT,
        anchor="rm",
    )
    exe = build(True)
    with TemporaryDirectory(dir=exe.parent) as tmp:
        for j, (name, f, y) in enumerate(zip(names, paths, vals, strict=True)):
            a = 36 + 498 * j
            txt(
                a,
                118,
                ["Cycles   128", "常规自适应", "窄面补采"][j],
                25,
                MINT if j == 2 else FG,
                True,
            )
            img = (
                convert(exe, f, Path(tmp) / "out.rgba", s)[0]
                .crop(box)
                .resize((468, 468), Image.Resampling.NEAREST)
            )
            panel.paste(img, (a, 156))
            x = a + (PATCH[1].start - box[0]) * 9.75
            h = 156 + (PATCH[0].start - box[1]) * 9.75
            draw.rectangle(
                (x - 3, h - 3, x + 5 * 9.75 + 3, h + 6 * 9.75 + 3),
                outline=GOLD,
                width=2,
            )
            txt(a, 678, f"框内线性均值     {y[PATCH].mean():.5f}", 23, FG)
            if j:
                txt(
                    a,
                    732,
                    f"与 Cycles 的偏差    {stat(y[PATCH], vals[0][PATCH])[0]:+.2f}%",
                    23,
                    MINT if j == 2 else GOLD,
                    True,
                )
    txt(
        36,
        802,
        "金框为预先固定的 5 × 6 像素。上方统一 AgX 显示，均值用显示转换前的 RGB 计算。",
        22,
        SOFT,
    )
    panel.save(d / "slot.png")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compare(root, first=123):
    label = "R8" if first in (137, 142) else "R7"
    runs = ["refPrior", "ref80e085"]
    paired = []
    clocks = []
    arrays = {}
    targets = {}
    for n in range(first, first + 3):
        d = root / f"round{n}"
        rows = read(d / "hot.csv")
        seeds = sorted({r["seed"] for r in rows}, key=int)
        assert len(seeds) == 3
        for seed in seeds:
            target = d / f"cycles/phone_dark_{seed}.f32"
            targets[seed] = image(target, 1280, 720).astype(float)
            files = [d / f"phone_dark/{m}_{seed}/linear.f32" for m in runs]
            a, b = [image(f, 1280, 720).astype(float) for f in files]
            arrays[seed] = b
            x, y = [
                [float(v["ms"]) for v in rows if v["seed"] == seed and v["mode"] == m]
                for m in runs
            ]
            assert len(x) == len(y) == 3
            for j, (u, v) in enumerate(zip(x, y, strict=True)):
                clocks.append(
                    {
                        "group": n,
                        "seed": seed,
                        "index": j + 1,
                        "before_ms": u,
                        "after_ms": v,
                        "diff_ms": v - u,
                        "within": v <= 100.7,
                    }
                )
            paired.append(
                {
                    "group": n,
                    "seed": seed,
                    "before_ms": np.median(x),
                    "after_ms": np.median(y),
                    "delta_ms": np.median(y) - np.median(x),
                    "before_sha": digest(files[0]),
                    "after_sha": digest(files[1]),
                    "changed_values": np.count_nonzero(a != b),
                    "max_abs_diff": abs(a - b).max(),
                    "target_sha": digest(target),
                }
            )
    results = []
    assert len(arrays) == 9
    for s, z in arrays.items():
        for t, r in targets.items():
            bias, err = stat(z, r)
            results.append(
                {
                    "scene": "phone_dark",
                    "seed": s,
                    "target": t,
                    "bias": bias,
                    "nrmse": err,
                    "passed": abs(bias) <= 2 and err <= 6,
                }
            )
    d = root / f"round{first}"
    for name, table in [("paired", paired), ("timings", clocks), ("cross81", results)]:
        save(d / f"{name}.csv", table)
    print(
        "cross",
        sum(r["passed"] for r in results),
        max(abs(r["bias"]) for r in results),
        max(r["nrmse"] for r in results),
    )
    print("changes", sum(v["changed_values"] for v in paired))
    for field in ["before_ms", "after_ms"]:
        for table in [clocks, paired]:
            a = np.array([r[field] for r in table])
            print(
                field,
                len(a),
                np.mean(a),
                np.median(a),
                a.min(),
                a.max(),
                np.sum(a <= 100.7),
            )
    print("paired medians", np.median([r["delta_ms"] for r in paired]))
    panel, draw, txt = canvas(1696, 838)
    txt(40, 52, f"手机    /    {label} 前后的 27 帧", 38, FG, True)
    txt(1656, 52, "每颗预热 1 帧，计 3 帧    ·    整帧毫秒", 24, SOFT, anchor="rm")
    vals = [x[k] for x in clocks for k in ["before_ms", "after_ms"]]
    low = int(min(vals + [90]) / 5) * 5
    high = int(max(vals + [105]) / 5 + 1) * 5
    yy = lambda n: round(640 - 454 * (n - low) / (high - low))
    for v in range(low, high + 1, max(5, 5 * ((high - low) // 35))):
        draw.line((126, yy(v), 1654, yy(v)), fill="#344451", width=1)
        txt(108, yy(v), f"{v}", 19, SOFT, anchor="rm")
    draw.line((126, yy(100.7), 1654, yy(100.7)), fill=GOLD, width=2)
    txt(42, 127, "●   接入前", 23, SOFT)
    txt(244, 127, f"●   {label}", 23, MINT)
    txt(1654, 127, "固定时限   100.7 ms", 23, GOLD, anchor="rm")
    for i, v in enumerate(clocks):
        x = 149 + i * 55 + (i // 3) * 6
        if i % 3 == 1:
            txt(x, 695, v["seed"], 20, FG, anchor="mm")
        if i % 3 == 0 and i:
            draw.line((x - 31, 185, x - 31, 661), fill="#344451", width=1)
        draw.line(
            (x - 6, yy(v["before_ms"]), x + 6, yy(v["after_ms"])),
            fill="#69747f",
            width=2,
        )
        for s, k, color in [(-6, "before_ms", SOFT), (6, "after_ms", MINT)]:
            y = yy(v[k])
            draw.ellipse((x + s - 6, y - 6, x + s + 6, y + 6), fill=color)
    txt(
        42,
        779,
        f"{label} 逐帧达标   {sum(r['within'] for r in clocks)} / 27     ·     九颗种子交叉画质   {sum(v['passed'] for v in results)} / 81     ·     接入前后线性输出逐字节一致   {sum(r['before_sha'] == r['after_sha'] for r in paired)} / 9",
        24,
        FG,
    )
    panel.save(d / "pair.png")


if __name__ == "__main__":
    {
        "slot": slot,
        "compare": compare,
        "strict": lambda root: compare(root, 129),
        "packet": lambda root: compare(root, 133),
        "r8": lambda root: compare(root, 137),
        "r8-reverse": lambda root: compare(root, 142),
        "r8-slot": lambda root: slot(root, 145),
    }[sys.argv[2]](Path(sys.argv[1]))
