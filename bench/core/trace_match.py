"""Fixed 128-sample Studio finals. Match the actual physical Cycles Metal frames."""

import re
import sys
from pathlib import Path
from statistics import median

import metal_batch as mb
import product_metal as pm
import r2_timing as timed
import trace_cycles as tc
from paired_pacing import save
from physics_r2_report import FG, GOLD, MINT, SOFT, canvas
from product_linear import image, load, tile
from trace_breakdown import SAFE, execute
from trace_panels import TITLES, counters

PROGRAM = pm.work / "v68/gpu_bench"
TUNED = {"NB_CORE_TRACE": "1"}
MODES = {"old": pm.flags["reference"], "base": {}, "fast": TUNED}
NAMES = {"old": "原路径", "base": "新内核基线", "fast": "着色优化"}


def worker(d, modes=MODES):
    mb.locked()
    for j, seed in enumerate(pm.seeds):
        for k, scene in enumerate(SAFE):
            for i in range(len(modes)):
                name = list(modes)[(i + j + k) % len(modes)]
                execute(
                    d,
                    scene,
                    f"{name}_{seed}",
                    {**modes[name], "DENOISE": "1"},
                    w=1280,
                    spp=128,
                    runs=4,
                    seed=seed,
                    program=PROGRAM,
                    raw=True,
                )


def assess(root, d, *, modes=MODES, names=NAMES, plan=None):
    sys.path.insert(0, str(timed.AUDIT))
    import accept as a

    spec = tc.config(root) if plan is None else plan
    adaptive = spec["cycles"]["use_adaptive_sampling"]
    # Adaptive is a single lease with a Cycles job and matching Neo jobs.
    receipts = [d] if adaptive else [d, d / "cycles"]
    cycles = d / "cycles"
    records = tc.verify(cycles, spec)
    for p in receipts:
        assert 0 < load(p / "lease.json")["seconds"] < 600
    counters(d)
    rows = []
    points = []
    panel, _, text = canvas(2016, 1112)
    text(38, 52, "成片追踪    /    同设置的 Cycles Metal", 42, FG, True)
    text(
        1972,
        53,
        (
            "1280 × 720   ·   自适应 0.05   ·   上限 128 spp"
            if adaptive
            else "1280 × 720   ·   固定 128 spp   ·   三个种子"
        ),
        24,
        MINT,
        False,
        "rm",
    )
    for j, name in enumerate(["Cycles", *names.values()]):
        text(40 + 494 * j, 126, name, 26, FG, True)
    for i, scene in enumerate(SAFE):
        keys = [f"{scene}_{s}" for s in pm.seeds]
        right = {k: image(cycles / (k + ".f32"), 1280, 720).astype(float) for k in keys}
        cy = median(median(records[k]["ms"]) for k in keys)
        y = 178 + i * 425
        text(40, y, TITLES[scene], 23, MINT, True)
        panel.paste(tile(a.mean_img(right, scene), 464, 261), (40, y + 29))
        text(40, y + 328, f"{cy:.1f} ms", 26)
        text(40, y + 368, "准确预滤  /  OIDN 高质量", 21, SOFT)
        base = {}
        for j, name in enumerate(modes, 1):
            left = {}
            stats = []
            for seed, k in zip(pm.seeds, keys, strict=True):
                dest = d / scene / f"{name}_{seed}"
                r = load(dest / "actual.json")
                p = load(dest / "plan.json")
                cfg = p["flags"]
                assert p["input"] == spec["cases"][k]["sha256"]
                assert (
                    cfg["NB_ADAPTIVE"] == ("0.05" if adaptive else "0")
                    and cfg["NB_PHYSICS_REFERENCE"] == "1"
                )
                assert (
                    cfg["NB_CORE_PACED"] == "1"
                    and cfg["NB_WAVEFRONT"] == "1"
                    and cfg["DENOISE"] == "1"
                )
                assert all(cfg[key] == v for key, v in modes[name].items())
                assert (r["w"], r["h"], r["spp"], r["seed"]) == (1280, 720, 128, seed)
                assert (
                    len(r["ms"]) == 3
                    and min(r["ms"]) > 0
                    and median(r["ms"]) == r["warm_ms"]
                )
                assert r["device"] == "metal" and r["denoiser"] == "oidn-quality-metal"
                assert (
                    not any(r["limits"])
                    and pm.digest(dest / "linear.f32") == r["linear_hash"]
                )
                log = (dest / "gpu.log").read_text()
                assert "Metal retry" not in log and log.count("backoff=true") == 4
                expected = "0.250" if adaptive else "0.000"
                assert log.count("steps 14, batch 1, adapt " + expected) == 4
                preset = cfg.get("NB_CORE_TRACE") == "1"
                assert ("core=true" in log) == (name != "old")
                assert ("preset=true fixed=true" in log) == preset
                assert ("sort_hits=true" in log) == (preset and scene == SAFE[0])
                assert "projected true" not in log
                cmd = [
                    float(t) for t in re.findall(r"hb: gpu kernel\s+([\d.]+) ms", log)
                ]
                assert len(cmd) == 4
                frame = left[k] = image(dest / "linear.f32", 1280, 720).astype(float)
                if name == "base":
                    base[k] = frame
                item = {
                    "scene": scene,
                    "mode": name,
                    "seed": seed,
                    "ms": r["warm_ms"],
                    "trace_ms": r["trace_ms"],
                    "denoise_ms": r["denoise_ms"],
                    "drift": r["drift"],
                    "gpu_ms": median(cmd[1:]),
                    "bands": log.count("oidn region Band"),
                    "median_gap_count": median(
                        [int(x) for x in re.findall(r"trace idle gaps=(\d+)", log)][1:]
                    ),
                    "cy_ms": median(records[k]["ms"]),
                    "raw_pct": a.nrmse(frame, right[k]),
                    "bias_pct": a.meanerr(frame, right[k]),
                    "vs_base_pct": a.nrmse(frame, base[k]) if name == "fast" else "",
                }
                points.append(item)
                stats.append(item)
            ind = a.compare_pair(
                "physics", scene, spec["cases"], left, right, left, right
            )
            error = stats[-1]["raw_pct"]
            bias = stats[-1]["bias_pct"]
            clean = all(q["drift"] == 0 for q in stats)
            ok = (
                clean
                and ind["spatial_passed"]
                and ind["passed"]
                and error <= 6
                and abs(bias) <= 2
            )
            totals = {
                k: median(x[k] for x in stats)
                for k in ("ms", "trace_ms", "gpu_ms", "denoise_ms")
            }
            total = totals["ms"]
            rows.append(
                {
                    "scene": scene,
                    "mode": name,
                    **totals,
                    "cycles_ms": cy,
                    "qualified": ok,
                    "speedup": cy / total if ok else "",
                    "spatial_pct": ind["nrmse_pct"],
                    "bias_pct": ind["delta_pct"],
                    "third_pct": error,
                    "third_bias_pct": bias,
                    "cycles_noise_pct": ind["cycles_half_error_pct"],
                    "neo_noise_pct": ind["neo_half_error_pct"],
                    "clean": clean,
                }
            )
            x = 40 + 494 * j
            panel.paste(tile(a.mean_img(left, scene), 464, 261), (x, y + 29))
            text(x, y + 328, f"{total:.1f} ms    追踪 {totals['trace_ms']:.1f} ms", 23)
            text(
                x,
                y + 368,
                f"线性 {ind['nrmse_pct']:.2f}%    留出 {error:.2f}%    "
                + ("通过" if ok else "未过"),
                21,
                MINT if ok else GOLD,
            )
    text(
        40,
        1062,
        "首两种子线性均值，同一显示变换。资格同时检查空间误差 ≤ 6%、平均能量偏差 ≤ 2%、第三种子和帧间一致性。",
        23,
        SOFT,
    )
    panel.save(d / "compare.png")
    save(d / "speed.csv", rows)
    save(d / "seed.csv", points)
    print((d / "speed.csv").read_text())


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    d = root / "round68"
    if sys.argv[2] == "worker":
        worker(d)
    elif sys.argv[2] == "run":
        assert not (d / SAFE[0]).exists() and PROGRAM.is_file()
        mb.batch(d, str(root), "worker")
    elif sys.argv[2] == "score":
        assess(root, d)
    else:
        raise SystemExit(2)
