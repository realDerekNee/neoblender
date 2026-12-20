"""Higher sample count CPU reference for the predeclared R96 glass patch only."""

import sys
from itertools import combinations, pairwise
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import product_metal as pm
from paired_pacing import save
from physics_r2_report import FG, GOLD, MINT, SOFT, canvas, read
from PIL import Image
from product_linear import load, tile
from trace_closeup import stat
from trace_sparse import SEEDS
from trace_sparse_report import window_patch
from trace_split_report import cy, decode, neo

IDS = (8311, 15493, 23887)


def blocks(a):
    assert a.shape == (69, 59, 3) and np.isfinite(a).all()
    xs, ys = (np.arange(5) * size // 4 for size in (59, 69))
    return np.stack(
        [[a[y:Y, x:X].mean((0, 1)) for x, X in pairwise(xs)] for y, Y in pairwise(ys)]
    )


def symmetric(x, y):
    return 100 * np.sqrt(
        2 * np.square(x - y).sum() / (np.square(x).sum() + np.square(y).sum())
    )


def generate(root):
    d = root / "round97"
    previous = root / "round96"
    assert load(previous / "discard.json")["timing_eligible"] is False
    timed = load(root / "round70/cycles/plan.json")
    other = load(root / "round84/cycles/meta.json")
    meta = load(d / "cycles/meta.json")
    for k in ("engine", "lens", "dof", "focus", "fstop", "input", "objects"):
        assert meta[k] == other[k]
    assert meta["crop"] == [619, 393, 59, 69]
    assert set(IDS).isdisjoint((*pm.seeds, *SEEDS, 1013, 2027, 4051))
    frames = {}
    contributions = []

    def add(tag, s, rgb, ch):
        assert ch.shape == (69, 59, 3, 3) and np.max(np.abs(ch.sum(2) - rgb)) < 1e-5
        frames[tag, s] = rgb
        shares = ch.sum((0, 1, 3)) / rgb.sum() * 100
        contributions.append(
            {
                "image": tag,
                "seed": s,
                "mean": rgb.mean(),
                "other_pct": shares[0],
                "reflection_pct": shares[1],
                "transmission_pct": shares[2],
                "max_abs_drift": np.max(np.abs(ch.sum(2) - rgb)),
            }
        )

    for s in IDS:
        rec = meta["jobs"][str(s)]
        assert rec["settings"] == {
            **timed["cycles"],
            "samples": 8192,
            "seed": s,
            "use_denoising": False,
            "denoising_use_gpu": False,
            "use_adaptive_sampling": False,
        }
        path = d / f"cycles/{s}.exr"
        assert rec["device"] == "CPU" and rec["sha"] == pm.digest(path)
        raw = decode(path, (59, 69))

        def combined(prefix, raw=raw):
            return np.stack([raw[prefix + "." + c] for c in "RGB"], -1).astype(float)

        def component(prefix):
            return combined(prefix + " Color") * (
                combined(prefix + " Direct") + combined(prefix + " Indirect")
            )

        o = component("Diffuse") + combined("Emission") + combined("Environment")
        add(
            "cy8192",
            s,
            combined("Combined"),
            np.stack([o, component("Glossy"), component("Transmission")], -2),
        )
    for s in pm.seeds:
        for source, folder, tag in [
            (cy, "round84", "cy512"),
            (neo, "round94", "neo512"),
        ]:
            x, ch, _ = source(root / folder, s)
            add(tag, s, window_patch(x), window_patch(ch))
    save(d / "components.csv", contributions)
    with ZipFile(previous / "patches.zip") as z:
        assert len(z.namelist()) == 9 and z.testzip() is None
        for item in sorted(z.namelist()):
            name, s = Path(item).stem.rsplit("_", 1)
            data = np.frombuffer(z.read(item), "<f4").reshape(69, 59, 3).astype(float)
            frames["cy128" if name == "cy" else name, int(s)] = data
    for r in read(previous / "window.csv"):
        seed = int(r["seed"])
        a, b = frames[r["mode"], seed], frames["cy128", seed]
        assert abs(stat(a, b)[1] - float(r["linear_pct"])) < 1e-7
    pairs = []
    for tag, ids in [
        ("cy8192", IDS),
        ("cy128", SEEDS),
        ("cy512", pm.seeds),
        ("neo512", pm.seeds),
    ]:
        for i, j in combinations(ids, 2):
            a, b = frames[tag, i], frames[tag, j]
            pairs.append(
                {
                    "image": tag,
                    "i": i,
                    "j": j,
                    "linear_pct": symmetric(a, b),
                    "blocks_pct": symmetric(blocks(a), blocks(b)),
                }
            )
    save(d / "dispersion.csv", pairs)
    for tag in ("cy8192", "cy512", "neo512", "cy128"):
        frames[tag, "mean"] = np.mean(
            [v for (k, _), v in frames.items() if k == tag], 0
        )
    ref = frames["cy8192", "mean"]
    # Same two CPU films as R95. Never infer the cost of a Metal job from these.
    control = [r for r in read(root / "round95/cpu.csv") if r["method"] == "hdr"]
    assert len(control) == 6
    rows = []
    for r in control:
        rows.append(
            {
                "seed": r["seed"],
                "first": r["first"],
                "source_sha256": r["raw_hash"],
                "ref": ref.mean(),
                "raw_mean": r["raw_mean"],
                "final_mean": r["mean"],
                "raw_delta_pct": 100 * (float(r["raw_mean"]) / ref.mean() - 1),
                "final_delta_pct": 100 * (float(r["mean"]) / ref.mean() - 1),
            }
        )
    save(d / "prefilter.csv", rows)
    guide, draw, mark = canvas(1560, 808)
    mark(36, 55, "同一块玻璃    /    检查原图和成片的能量", 36, FG, True)
    mark(1523, 55, "两线程 CPU    ·    96 上限", 23, MINT, False, "rm")
    mark(
        36,
        121,
        "每行对照同一个 8192 spp × 3 的 Cycles 未滤波参考。横轴为相对能量偏差。",
        22,
        SOFT,
    )
    x0, dx = 1090, 9.5
    for k in (-70, -60, -50, -40, -30, -20, -10, 0, 10, 20, 30):
        x = x0 + k * dx
        draw.line((x, 214, x, 664), fill=SOFT if k == 0 else "#283747", width=2)
        mark(x + 20, 181, f"{k}%", 19, SOFT, False, "rm")
    mark(36, 181, "采样下限", 21, FG, True)
    mark(203, 181, "种子", 21, FG, True)
    for j, r in enumerate(
        sorted(rows, key=lambda a: (int(a["first"]), int(a["seed"])))
    ):
        y = 245 + 75 * j
        mark(38, y, r["first"], 24, FG, True)
        mark(203, y, r["seed"], 23, SOFT)
        a, b = x0 + r["raw_delta_pct"] * dx, x0 + r["final_delta_pct"] * dx
        draw.line((a, y, b, y), fill=SOFT, width=2)
        for x, col, bias, left in (
            (a, GOLD, r["raw_delta_pct"], True),
            (b, MINT, r["final_delta_pct"], False),
        ):
            draw.ellipse((x - 7, y - 7, x + 7, y + 7), fill=col)
            mark(
                x + (-17 if left else 17),
                y,
                f"{bias:+.2f}%",
                19,
                col,
                True,
                "rm" if left else "lm",
            )
    mark(36, 716, "橙色为降噪前", 23, GOLD, True)
    mark(265, 716, "绿色为降噪和重建后", 23, MINT, True)
    mark(
        36,
        768,
        "第 95 轮整帧试验，按 4071 像素统计。这里只更换诊断参考，原始图和成片未更改。",
        21,
        SOFT,
    )
    guide.save(d / "prefilter.png")
    summaries = []
    for (tag, seed), v in frames.items():
        if tag == "cy8192" and seed != "mean":
            continue
        bias, err = stat(v, ref)
        block = stat(blocks(v), blocks(ref))[1]
        summaries.append(
            {
                "image": tag,
                "seed": seed,
                "mean": v.mean(),
                "bias_pct": bias,
                "linear_pct": err,
                "blocks_pct": block,
                "near_black_pct": 100 * np.mean(v.mean(-1) < 0.0001),
            }
        )
    save(d / "reference.csv", summaries)
    metrics = {(v["image"], v["seed"]): v for v in summaries}
    board, _, txt = canvas(1710, 1040)
    txt(34, 53, "瓶身暗区    /    用更高采样核对橙色光斑", 38, FG, True)
    txt(1670, 53, "同一 59 × 69 区域    ·    不计时", 23, MINT, False, "rm")
    names = [
        "Cycles 原始均值",
        "Cycles 成片",
        "Neo 下限 8",
        "Neo 下限 48",
        "Neo 下限 96",
    ]
    ids = [
        ("cy8192", "mean"),
        ("cy128", 1877),
        ("ref8", 1877),
        ("ref48", 1877),
        ("ref96", 1877),
    ]
    for j, (name, k) in enumerate(zip(names, ids, strict=True)):
        x = 35 + 333 * j
        txt(x, 129, name, 25, FG, True)
        txt(
            x,
            172,
            (
                "3 × 8192   ·   CPU"
                if not j
                else "128 上限   ·   Metal"
                if j == 1
                else "96 上限   ·   Metal"
            ),
            20,
            SOFT,
        )
        a = frames[k]
        board.paste(tile(a, 295, 345), (x, 214))
        txt(x, 605, f"线性均值   {a.mean():.5f}", 23, FG, True)
        grid = tile(blocks(a), 4, 4).resize((160, 176), Image.Resampling.NEAREST)
        board.paste(grid, (x, 657))
        r = metrics[k]
        if j:
            txt(x + 174, 683, "分区误差", 20, SOFT)
            txt(x + 174, 727, f"{r['blocks_pct']:.2f}%", 23, MINT, True)
            txt(x + 174, 774, "能量", 20, SOFT)
            txt(x + 174, 813, f"{r['bias_pct']:+.1f}%", 22, FG, True)
        else:
            txt(x + 174, 697, "4 × 4", 22, FG, True)
            txt(x + 174, 745, "分区均值", 21, SOFT)
    txt(
        34,
        895,
        "后四列取种子 1877。下排将原始线性图分成 16 区，每区逐通道平均后计算对第一列的 NRMSE。能量按原区域计算。",
        21,
        SOFT,
    )
    txt(
        34,
        966,
        "仅供诊断。三颗独立高采样参考仍有噪声，不能据此替换原 Cycles 128 档的整帧判据。第 96 轮计时保持撤销。",
        22,
        GOLD,
    )
    board.save(d / "compare.png")


if __name__ == "__main__":
    generate(Path(sys.argv[1]).resolve())
