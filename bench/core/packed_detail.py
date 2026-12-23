"""Check costs, adaptive populations and local error of the paced product frames."""

import re
import sys
from pathlib import Path
from statistics import median

import numpy as np
from paired_pacing import MODES, pm, save
from physics_r2_report import FG, MINT, SOFT, canvas
from PIL import Image
from product_linear import image, load, tile

N = 128


def worst(frame, ref):
    sq = np.square(frame - ref).sum(axis=-1)
    s = np.pad(sq.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    windows = s[N:, N:] + s[:-N, :-N] - s[N:, :-N] - s[:-N, N:]
    y, x = np.unravel_index(windows.argmax(), windows.shape)
    return int(x), int(y), float(100 * windows[y, x] / sq.sum())


def stats(folder, fixed):
    log = (folder / "gpu.log").read_text()
    rec = load(folder / "actual.json")
    assert rec["drift"] == 0 and pm.digest(folder / "linear.f32") == rec["file_sha256"]
    frames = log.split("hb: metal wf")[1:]
    assert len(frames) == 4
    rows, masks = [], []
    for part in frames:
        assert (
            "batch 1, adapt " + ("0.000" if fixed else "0.250") in part.splitlines()[0]
        )
        elapsed = float(re.search(r"gpu kernel\s+([.0-9]+) ms", part)[1])
        idle = int(re.search(r"trace idle gaps=(\d+)", part)[1])
        commands = int(re.search(r"commands n=(\d+)", part)[1])
        samples = [
            (int(k), int(n))
            for n, k in re.findall(r"active (\d+)/331776 after (\d+)", part)
        ]
        assert (not samples) == fixed
        total, prev, live = 0, 0, pm.w * pm.h
        for index, count in samples + [(pm.spp, 0)]:
            assert prev <= index <= pm.spp and 0 <= count <= live
            total += live * (index - prev)
            live, prev = count, index
        masks.append(samples)
        rows.append((elapsed, idle, commands, total / (pm.w * pm.h)))
    assert masks.count(masks[0]) == 4
    return masks[0], [median(col) for col in zip(*rows[1:])]


def main(root):
    d = root / "round61"
    rows, details = [], []
    panel, _, text = canvas(1860, 1268)
    text(40, 57, "局部复核   /   自适应采样", 38, FG, True)
    text(1818, 57, "128 × 128  ·  放大两倍", 25, MINT, True, "rm")
    text(
        40,
        113,
        "按全图预滤相对 Cycles 的最大平方误差定位。所有方案查看相同位置。最后两列为分区双预滤的线性绝对差。",
        23,
        SOFT,
    )
    for j, title in enumerate(
        [
            "Cycles",
            "全图预滤",
            "分区双预滤",
            "选择性预滤",
            "与 Cycles 差 × 4",
            "与全图差 × 16",
        ]
    ):
        text(179 + 307 * j, 174, title, 23, FG, True, "mm")
    for idx, (scene, title) in enumerate(zip(pm.subjects, ["手机", "香水", "音箱"])):
        frames = {tag: [] for tag in ("cycles", "full", "packed", "pilot")}
        for seed in pm.seeds:
            key = f"{scene}_{seed}"
            populations = {}
            for tag in MODES:
                folder = d / tag / key
                pop, (ms, gaps, commands, spp) = stats(folder, tag.startswith("fixed_"))
                populations[tag] = pop
                rows.append(
                    {
                        "scene": scene,
                        "seed": seed,
                        "variant": tag,
                        "active": str(pop),
                        "mean_spp": spp,
                        "kernel_ms": ms,
                        "gaps": gaps,
                        "gap_budget_ms": gaps * 3,
                        "commands": commands,
                    }
                )
                if tag in frames:
                    frames[tag].append(image(folder / "linear.f32").astype(float))
            assert populations["full"] == populations["packed"] == populations["pilot"]
            frames["cycles"].append(
                image(root / "round57/cycles" / (key + ".f32")).astype(float)
            )
        for label, selection in [("pair", slice(0, 2)), ("holdout", slice(2, 3))]:
            imgs = {k: np.mean(v[selection], axis=0) for k, v in frames.items()}
            cy, full = imgs["cycles"], imgs["full"]
            x, y, share = worst(full, cy)
            patch = np.s_[y : y + N, x : x + N, :]

            def error(a, b):
                return 100 * np.sqrt(np.mean((a - b) ** 2) / np.mean(b**2))

            for name in ("full", "packed", "pilot"):
                img = imgs[name]
                details.append(
                    {
                        "scene": scene,
                        "set": label,
                        "variant": name,
                        "x": x,
                        "y": y,
                        "full_sse_pct": share,
                        "patch_vs_cycles_pct": error(img[patch], cy[patch]),
                        "patch_vs_full_pct": error(img[patch], full[patch]),
                        "frame_vs_full_pct": error(img, full),
                    }
                )
            if label == "pair":
                top = 250 + 340 * idx
                text(
                    52,
                    top - 25,
                    f"{title}    x={x}   y={y}     占全图预滤平方误差 {share:.1f}%",
                    21,
                    MINT,
                    True,
                )
                packed = imgs["packed"]
                for j, frame in enumerate(
                    [
                        cy,
                        full,
                        packed,
                        imgs["pilot"],
                        4 * abs(packed - cy),
                        16 * abs(packed - full),
                    ]
                ):
                    crop = tile(frame[patch], N, N).resize(
                        (256, 256), Image.Resampling.NEAREST
                    )
                    panel.paste(crop, (51 + j * 307, top))
    text(
        40,
        1220,
        "两种子均值。差图先按标注倍数放大，再与其他列一起用 x/(1+x) 转为 sRGB。留出种子独立定位，见表格。",
        21,
        SOFT,
    )
    panel.save(d / "detail.png")
    save(d / "detail.csv", details)
    save(d / "cost.csv", rows)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
