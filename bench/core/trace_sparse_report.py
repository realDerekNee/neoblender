"""Independent coverage check inside the fixed amber patch. Never re-rank on this result."""

import json
import sys
from pathlib import Path

import numpy as np
import product_metal as pm
from paired_pacing import save
from physics_r2_report import FG, GOLD, MINT, SOFT, canvas, read
from product_linear import image, load, tile
from trace_closeup import stat
from trace_products import seed_set
from trace_sparse import ARMS, SC, SEEDS, SNAPSHOT
from trace_sparse_cpu import WINDOW
from trace_split_report import cy, decode, neo


def window_patch(a):
    return a[201:270, 107:166]


def coverage(x):
    assert x.shape == (69, 59, 3) and np.isfinite(x).all()
    return {
        "mean": float(x.mean()),
        "near_black_pct": 100 * np.mean(x.mean(axis=-1) < 0.0001),
        "red": x[:, :, 0].mean(),
        "green": x[:, :, 1].mean(),
        "blue": x[:, :, 2].mean(),
    }


def frames(root, n):
    assert n in (90, 96)
    d = root / f"round{n}"
    seeds = seed_set(79) if n == 90 else SEEDS
    films = read(d / "seed.csv")
    table = [v for v in read(d / "speed.csv") if v["scene"] == SC]
    if n == 96:
        assert {r["mode"] for r in table} == {m for m, _, _, _ in ARMS}
    cases = {}
    for s in seeds:
        cases[s, "cy"] = image(d / f"cycles/{SC}_{s}.f32", 1280, 720)
    entries = []
    cross = []
    for row in table:
        mode = row["mode"]
        for seed in seeds:
            (v,) = [
                x
                for x in films
                if x["scene"] == SC and x["mode"] == mode and int(x["seed"]) == seed
            ]
            p = d / SC / f"{mode}_{seed}" / "linear.f32"
            assert pm.digest(p) == v["hash"]
            a = cases[seed, mode] = image(p, 1280, 720)
            b = cases[seed, "cy"]
            w, z = a[WINDOW].astype(float), b[WINDOW].astype(float)
            bias, err = stat(w, z)
            fraction = (
                100 * np.square(w - z).sum() / np.square(a.astype(float) - b).sum()
            )
            entries.append(
                {
                    "seed": seed,
                    "mode": mode,
                    "glossy": row["glossy"],
                    "hash": v["hash"],
                    **coverage(w),
                    "cy_mean": z.mean(),
                    "cy_near_black_pct": coverage(z)["near_black_pct"],
                    "energy_pct": bias,
                    "linear_pct": err,
                    "squared_share_pct": fraction,
                    "whole_pct": v["raw_pct"],
                    "whole_energy_pct": v["bias_pct"],
                    "local_within": abs(bias) <= 2 and err <= 6,
                }
            )
            for t in seeds:
                delta, raw = stat(a.astype(float), cases[t, "cy"].astype(float))
                if seed == t:
                    assert abs(raw - float(v["raw_pct"])) < 1e-6
                cross.append(
                    {
                        "mode": mode,
                        "neo": seed,
                        "cy": t,
                        "energy_pct": delta,
                        "linear_pct": raw,
                        "within": abs(delta) <= 2 and raw <= 6,
                    }
                )
    return cases, entries, cross


def initial(root):
    d = root / "round95"
    _cases, entries, _ = frames(root, 90)
    save(d / "observed.csv", entries)
    raw = []
    for s in pm.seeds:
        a = window_patch(cy(root / "round84", s)[0])
        b = window_patch(neo(root / "round94", s)[0])
        f = root / "round84/cy_guides" / f"{s}.exr"
        assert pm.digest(f) == load(f.parent / "meta.json")["jobs"][str(s)]["sha"]
        g = decode(f)
        c = window_patch(np.stack([g["Combined." + k] for k in "RGB"], -1))
        h = root / f"round94/nb_guides/{s}/raw.aov"
        assert pm.digest(h) == load(h.parent / "film.json")["raw"]
        e = window_patch(np.fromfile(h, "<f4", offset=8).reshape(3, 416, 256, 3)[0])
        for name, v in zip(
            ("cy512", "neo512", "cy128", "neo128"), (a, b, c, e), strict=True
        ):
            raw.append({"seed": s, "mode": name, **coverage(v)})
    save(d / "raw.csv", raw)
    rows = read(d / "cpu.csv")
    assert len(rows) == 18
    for s in pm.seeds[:2]:
        for floor in (8, 48, 96):
            rr = [r for r in rows if int(r["seed"]) == s and int(r["first"]) == floor]
            assert len(rr) == 3 and len({r["raw_hash"] for r in rr}) == 1
    board, _, txt = canvas(1678, 1100)
    txt(36, 52, "香水暗区    /    过早停采会漏掉稀少的透射路径", 36, FG, True)
    txt(1634, 52, "CPU 分析   ·   不作速度换算", 22, MINT, False, "rm")
    for i, label in enumerate(
        ["Cycles 128 成片", "Neo 首检 8", "Neo 首检 48", "Neo 固定 96"]
    ):
        txt(34 + i * 407, 122, label, 25, FG, True)
    for i, s in enumerate(pm.seeds[:2]):
        y = 165 + i * 388
        ref = image(root / f"round70/cycles/{SC}_{s}.f32", 1280, 720)
        board.paste(tile(ref[372:480, 544:736], 384, 216), (34, y))
        txt(34, y + 255, f"种子 {s}   ·   Metal 参考", 22, FG, True)
        txt(34, y + 300, f"暗区均值 {ref[WINDOW].mean():.4f}", 22, SOFT)
        from PIL import Image

        for j, first in enumerate((8, 48, 96)):
            (r,) = [
                t
                for t in rows
                if int(t["seed"]) == s
                and int(t["first"]) == first
                and t["method"] == "hdr"
            ]
            x = 441 + j * 407
            with Image.open(d / f"s{s}_{first}_hdr.png") as im:
                board.paste(im, (x, y))
            txt(x, y + 255, f"暗区均值 {float(r['mean']):.4f}", 22, FG, True)
            txt(
                x,
                y + 300,
                f"近黑 {100 * float(r['zero']):.1f}%   ·   整帧 {float(r['linear']):.3f}%",
                21,
                MINT if float(r["zero"]) <= 0.02 else GOLD,
            )
    txt(
        36,
        967,
        "三组仅改采样首检，96 上限、0.075 阈值、HDR 光路辅助图与高质量颜色网络一致。裁片以同一显示变换放大两倍。",
        22,
        SOFT,
    )
    txt(
        36,
        1027,
        "暗区为固定的 59 × 69 像素，近黑指 RGB 均值小于 0.0001。这个框在看到第 90 轮成片后选定。",
        22,
        SOFT,
    )
    board.save(d / "compare.png")
    for name in ("cy512", "neo512", "cy128", "neo128"):
        r = [x for x in raw if x["mode"] == name]
        print(
            name,
            np.mean([x["mean"] for x in r]),
            np.mean([x["near_black_pct"] for x in r]),
        )
    for r in entries:
        if r["mode"] == "refspan7s96":
            print(
                r["seed"],
                *[
                    round(r[k], 5)
                    for k in (
                        "mean",
                        "cy_mean",
                        "near_black_pct",
                        "linear_pct",
                        "squared_share_pct",
                    )
                ],
            )


def final(root):
    d = root / "round96"
    cases, entries, cross = frames(root, 96)
    save(d / "window.csv", entries)
    save(d / "cross.csv", cross)
    data = {(r["mode"], r["seed"]): r for r in entries}
    rows = {r["mode"]: r for r in read(d / "speed.csv")}
    board, _, txt = canvas(1700, 1410)
    txt(36, 53, "香水暗区    /    只延长命中玻璃的采样", 38, FG, True)
    txt(1664, 53, "Mac mini    ·    Metal    ·    独立三种子", 24, MINT, False, "rm")
    for i, label in enumerate(
        [
            "Cycles    /    128 上限",
            "基线    /    8 样本",
            "主选    /    48 样本",
            "对照    /    96 样本",
        ]
    ):
        txt(33 + i * 413, 122, label, 25, FG, True)
    for i, s in enumerate(SEEDS):
        for j, m in enumerate(("cy", "ref8", "ref48", "ref96")):
            x = 33 + j * 413
            y = 159 + i * 366
            a = cases[s, m]
            board.paste(tile(a[372:480, 544:736], 392, 221), (x, y))
            vals = coverage(a[WINDOW])
            txt(
                x,
                y + 256,
                f"暗区 {vals['mean']:.4f}    ·    近黑 {vals['near_black_pct']:.1f}%",
                22,
                FG,
                True,
            )
            if m == "cy":
                txt(x, y + 299, f"种子 {s}", 22, SOFT)
            else:
                r = data[m, s]
                txt(
                    x,
                    y + 299,
                    f"局部 {r['linear_pct']:.1f}%    ·    整帧 {float(r['whole_pct']):.3f}%",
                    21,
                    MINT if float(r["whole_pct"]) <= 6 else GOLD,
                )
    txt(
        36,
        1281,
        "后三列的样本数为玻璃区域下限，均为 96 上限、光泽 12。暗区按同一 59 × 69 像素统计。所有百分误差为线性 NRMSE。",
        22,
        SOFT,
    )
    txt(
        36,
        1344,
        "取同一曝光与坐标。近黑按单像素 RGB 均值小于 0.0001 统计。局部误差与整帧过线分开报告。",
        22,
        SOFT,
    )
    board.save(d / "compare.png")
    out = []
    for mode, r in rows.items():
        v = [data[mode, s] for s in SEEDS]
        improves = all(
            x["linear_pct"] < data["ref8", x["seed"]]["linear_pct"]
            and x["near_black_pct"] <= 2
            for x in v
        )
        pairs = [q for q in cross if q["mode"] == mode]
        item = {
            "mode": mode,
            "frame_pass": r["qualified"],
            "improved": improves,
            "local_pass": all(x["local_within"] for x in v),
            "cross_pass": sum(t["within"] for t in pairs),
            "cross_worst_pct": max(t["linear_pct"] for t in pairs),
            "near_black_max": max(x["near_black_pct"] for x in v),
            "local_worst_pct": max(x["linear_pct"] for x in v),
            "bias_max_pct": max(abs(x["energy_pct"]) for x in v),
            "mean_local": np.mean([x["mean"] for x in v]),
            "mean_cy": np.mean([x["cy_mean"] for x in v]),
            "ms": r["ms"],
            "speed": r["speed"],
        }
        out.append(item)
        print(mode, item)
    save(d / "checks.csv", out)
    main = next(t for t in out if t["mode"] == "ref48")
    row = rows["ref48"]
    settings = load(d / SC / f"ref48_{SEEDS[0]}" / "plan.json")
    flags = {
        k: v
        for k, v in settings["flags"].items()
        if (k.startswith("NB_") or k == "RAYON_NUM_THREADS")
        and k not in {"NB_DEBUG", "NB_OIDN_DEBUG"}
    }
    if row["speed"] and main["improved"]:
        spec = {
            "revision": SNAPSHOT,
            "scene": SC,
            "scene_sha256": settings["input"],
            "opt_in": True,
            "spp": 96,
            "glossy": 12,
            "denoise": True,
            "width": 1280,
            "height": 720,
            "environment": flags,
            "seeds": list(SEEDS),
            "frame_pass": True,
            "local_pass": main["local_pass"],
        }
        (d / "profile.json").write_text(json.dumps(spec, indent=2) + "\n")
    panel, _, caption = canvas(2640, 934)
    for j, (label, m) in enumerate(
        [
            ("Cycles Metal    /    128 上限", "cy"),
            ("Neo Metal    /    96 上限    ·    玻璃至少 48", "ref48"),
        ]
    ):
        x = 32 + 1296 * j
        caption(x, 52, label, 34, FG, True)
        panel.paste(tile(cases[SEEDS[-1], m], 1280, 720), (x, 102))
    caption(
        32,
        871,
        f"种子 {SEEDS[-1]}    ·    每侧原尺寸 1280 × 720    ·    光泽反弹上限 12    ·    同一显示变换",
        26,
        SOFT,
    )
    r = data["ref48", SEEDS[-1]]
    caption(
        2604,
        871,
        f"本张整帧线性 {float(r['whole_pct']):.3f}%    ·    暗区线性 {r['linear_pct']:.2f}%",
        25,
        FG,
        True,
        "rm",
    )
    panel.save(d / "perfume.png")


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    if sys.argv[2] == "95":
        initial(root)
    elif sys.argv[2] == "96":
        final(root)
    else:
        raise ValueError(sys.argv[2])
