"""Separate sample allocation, queue compaction, lobes and opaque hit sorting."""

import itertools
import re
import sys
from pathlib import Path
from statistics import median

import metal_batch as mb
import numpy as np
import product_metal as pm
import trace_adaptive as ta
import trace_match as tm
from paired_pacing import save
from physics_r2_report import FG, GOLD, MINT, PANEL, SOFT, canvas
from PIL import Image
from product_linear import image, load, tile
from trace_breakdown import SAFE
from trace_panels import TITLES, counters, png

# Same sampling decision intervals for the first four treatments.
MODES = {
    "dense": {**ta.ADAPT, "NB_CORE_PACK": "0"},
    "compact": ta.ADAPT,
    "shade": {**ta.PRESET, "NB_CORE_SORT": "0"},
    "sort": ta.PRESET,
    "focus": {
        k: v
        for k, v in ta.FOCUS.items()
        if k not in ("NB_CORE_AUX", "NB_CORE_ROI", "NB_CORE_OIDN_BATCH")
    },
}
LABELS = {
    "dense": "普通队列",
    "compact": "压缩活跃像素",
    "shade": "再加着色优化",
    "sort": "再加命中分组",
    "focus": "再加分段停采",
}
N = 1280 * 720


def allocation(dest):
    rec = load(dest / "actual.json")
    data = (dest / "gpu.log").read_text().split("hb: metal wf")[1:]
    assert len(data) == 4 and rec["spp"] == 128
    reads = []
    for log in data:
        changes = [
            (int(c), int(k))
            for c, k in re.findall(r"nb: active (\d+)/921600 after (\d+)", log)
        ]
        assert changes and "adapt 0.250" in log
        last, live, paths = 0, N, 0
        for count, stop in [*changes, (0, 128)]:
            assert last < stop <= 128 and 0 <= count <= N
            paths += (stop - last) * live
            live, last = count, stop
        cb = int(re.search(r"ms \((\d+) command buffers", log)[1])
        gap = int(re.search(r"idle gaps=(\d+)", log)[1])
        reads.append((paths, cb, gap, changes))
    paths, commands, gap, schedule = reads[1 + rec["ms"].index(rec["warm_ms"])]
    return {
        "samples": paths,
        "avg_spp": paths / N,
        "commands": commands,
        "gap_count": gap,
        "same_schedule": all(entry[3] == schedule for entry in reads),
        "checks": " ".join(f"{s}:{c}" for c, s in schedule),
    }


def info(d):
    seed = []
    for file in sorted(d.glob("*/*/actual.json")):
        name, tag = file.parent.name.rsplit("_", 1)
        seed.append(
            {
                "scene": file.parents[1].name,
                "mode": name,
                "seed": tag,
                **allocation(file.parent),
            }
        )
    save(d / "allocation.csv", seed)
    for scene in SAFE:
        for name in sorted({s["mode"] for s in seed}):
            selected = [s for s in seed if s["scene"] == scene and s["mode"] == name]
            print(
                scene,
                name,
                *(
                    round(median(r[k] for r in selected), 3)
                    for k in ["avg_spp", "commands", "gap_count"]
                ),
            )


def adjacent(d):
    # Compare different configurations separately from within-process drift.
    rows = []
    for scene in SAFE:
        for seed in pm.seeds:
            for name, other in itertools.pairwise(MODES):
                tags = (f"{name}_{seed}", f"{other}_{seed}")
                paths = [d / scene / tag for tag in tags]
                a, b = [
                    image(path / "linear.f32", 1280, 720).astype(float)
                    for path in paths
                ]
                x, y = [np.asarray(Image.open(png(d, scene, tag)), int) for tag in tags]
                delta = np.abs(x - y).max(axis=-1)
                rows.append(
                    {
                        "scene": scene,
                        "seed": seed,
                        "from": name,
                        "to": other,
                        "same_checks": allocation(paths[0])["checks"]
                        == allocation(paths[1])["checks"],
                        "nrmse_pct": 100 * np.sqrt(np.sum((a - b) ** 2) / np.sum(a**2)),
                        "exact_linear": bool(np.array_equal(a, b)),
                        "changed_pixels": int(np.count_nonzero(delta)),
                        "max_byte_difference": int(delta.max()),
                        "over_eight": int(np.count_nonzero(delta > 8)),
                    }
                )
    save(d / "adjacent.csv", rows)


def score(root, d):
    sys.path.insert(0, str(tm.timed.AUDIT))
    import accept as a

    assert 0 < load(d / "lease.json")["seconds"] < 600
    info(d)
    counters(d)
    adjacent(d)
    cy = root / "round70/cycles"
    assert 0 < load(cy.parent / "lease.json")["seconds"] < 600
    plan = ta.config(root)
    actual = ta.tc.verify(cy, plan)
    records = []
    rows = []
    board, draw, text = canvas(1950, 1090)
    text(44, 51, "把追踪时间逐项拆开", 40, FG, True)
    text(
        1906,
        53,
        "720p   ·   自适应 0.05   ·   128 spp 上限   ·   同档全图 OIDN",
        23,
        SOFT,
        False,
        "rm",
    )
    for j, scene in enumerate(SAFE):
        prev = 0.0
        y = 119 + 450 * j
        draw.rounded_rectangle((35, y, 1916, y + 430), 14, PANEL)
        text(64, y + 47, TITLES[scene], 26, MINT, True)
        ref = {
            f"{scene}_{s}": image(cy / f"{scene}_{s}.f32", 1280, 720).astype(float)
            for s in pm.seeds
        }
        t = median(median(actual[k]["ms"]) for k in ref)
        first = {}
        for i, name in enumerate(MODES):
            batch = []
            samples = {}
            for s in pm.seeds:
                k = f"{scene}_{s}"
                path = d / scene / f"{name}_{s}"
                rec = load(path / "actual.json")
                cfg = load(path / "plan.json")
                assert (
                    cfg["sha256"] == pm.digest(tm.PROGRAM)
                    and cfg["input"] == plan["cases"][k]["sha256"]
                )
                assert all(cfg["flags"][kk] == v for kk, v in MODES[name].items())
                assert (
                    rec["seed"] == s
                    and rec["spp"] == 128
                    and rec["denoiser"] == "oidn-quality-metal"
                )
                assert pm.digest(path / "linear.f32") == rec["linear_hash"]
                log = (path / "gpu.log").read_text()
                assert ("sort_hits=true" in log) == (
                    scene == SAFE[0] and name in ["sort", "focus"]
                )
                assert "oidn region Band" not in log and not any(rec["limits"])
                times = [float(x) for x in re.findall(r"gpu kernel\s+([\d.]+) ms", log)]
                assert len(times) == 4
                frame = samples[k] = image(path / "linear.f32", 1280, 720).astype(float)
                if i == 0:
                    first[k] = frame
                row = {
                    "scene": scene,
                    "mode": name,
                    "seed": s,
                    **allocation(path),
                    "drift": rec["drift"],
                    "ms": rec["warm_ms"],
                    "trace_ms": rec["trace_ms"],
                    "gpu_ms": median(times[1:]),
                    "den_ms": rec["denoise_ms"],
                    "vs_dense_pct": a.nrmse(frame, first[k]),
                }
                records.append(row)
                batch.append(row)
            metric = a.compare_pair(
                "physics", scene, plan["cases"], samples, ref, samples, ref
            )
            hold = f"{scene}_{pm.seeds[-1]}"
            error = a.nrmse(samples[hold], ref[hold])
            delta = a.meanerr(samples[hold], ref[hold])
            clean = all(r["drift"] == 0 and r["same_schedule"] for r in batch)
            ok = (
                clean
                and metric["passed"]
                and metric["spatial_passed"]
                and error <= 6
                and abs(delta) <= 2
            )
            vals = {
                label: median(r[label] for r in batch)
                for label in (
                    "ms",
                    "trace_ms",
                    "gpu_ms",
                    "den_ms",
                    "avg_spp",
                    "commands",
                    "gap_count",
                )
            }
            time = vals["trace_ms"]
            rows.append(
                {
                    "scene": scene,
                    "mode": name,
                    **vals,
                    "trace_saved_ms": prev - time if i else "",
                    "cycles_ms": t,
                    "mean_pct": metric["delta_pct"],
                    "spatial_pct": metric["nrmse_pct"],
                    "holdout_pct": error,
                    "holdout_bias_pct": delta,
                    "clean": clean,
                    "qualified": ok,
                    "max_vs_dense_pct": max(r["vs_dense_pct"] for r in batch),
                }
            )
            prev = time
            if name in ("dense", "focus"):
                x = 64 if name == "dense" else 452
                board.paste(tile(a.mean_img(samples, scene), 368, 207), (x, y + 90))
                text(x, y + 331, LABELS[name], 22)
                text(
                    x,
                    y + 373,
                    f"{vals['avg_spp']:.2f} spp    线性误差 {metric['nrmse_pct']:.2f}%",
                    19,
                    SOFT,
                )
            line = y + 104 + i * 63
            text(852, line, LABELS[name], 22)
            draw.rectangle(
                (1073, line - 15, 1073 + time * 0.47, line + 15), fill="#607788"
            )
            draw.rectangle(
                (1073, line - 15, 1073 + vals["gpu_ms"] * 0.47, line + 15), fill=MINT
            )
            text(1720, line, f"{time:.0f} ms", 21, FG, True, "rm")
            text(1870, line, f"{vals['commands']} 条", 21, SOFT, False, "rm")
        text(850, y + 49, "GPU 内核与其他追踪时间", 22, MINT, True)
        text(1870, y + 49, "命令数", 20, SOFT, False, "rm")
    text(
        40,
        1051,
        "条形全长为追踪中位数，青色为 GPU 内核时间。香水跳过命中分组，对应两行使用同一配置，差异反映重复测量波动。",
        22,
        GOLD,
    )
    board.save(d / "compare.png")
    save(d / "speed.csv", rows)
    save(d / "seed.csv", records)
    print((d / "speed.csv").read_text())


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    d = root / "round72"
    if sys.argv[2] == "run":
        assert not d.exists() and (root / "round70/lease.json").exists()
        mb.batch(d, str(root), "worker")
    elif sys.argv[2] == "worker":
        tm.worker(d, MODES)
    elif sys.argv[2] == "score":
        score(root, d)
    elif sys.argv[2] == "counts":
        info(root / "round70")
    else:
        raise SystemExit(2)
