"""Separate eq6 display check. No comparison to physical linear times."""

import csv
import sys
from pathlib import Path
from statistics import median

import metal_batch as mb
import product_metal as pm
from eq6_compare import digest, load
from paired_pacing import save
from physics_r2_report import FG, GOLD, MINT, SOFT, canvas
from product_score import Ref, gate
from trace_breakdown import SAFE, execute
from trace_match import PROGRAM
from trace_panels import TITLES, counters, png, tile

# Same traced sample count and GPU denoiser. Times include all pacing.
CAP = {SAFE[0]: 128, SAFE[1]: 192}
LOW = {SAFE[0]: 96, SAFE[1]: 160}
ARMS = {
    "old": pm.flags["reference"],
    "base": {},
    "fast": {"NB_CORE_TRACE": "1"},
}


def worker(d):
    mb.locked()
    for i, scene in enumerate(SAFE):
        for name in ["old", "base", "fast"] if i == 0 else ["fast", "base", "old"]:
            opts = {"DENOISE": "1", "NB_PHYSICS_REFERENCE": "0", **ARMS[name]}
            execute(
                d,
                scene,
                name,
                opts,
                w=1280,
                spp=CAP[scene],
                runs=4,
                seed=42,
                program=PROGRAM,
                raw=True,
            )
        execute(
            d,
            scene,
            "low",
            {"DENOISE": "1", "NB_PHYSICS_REFERENCE": "0", **ARMS["fast"]},
            w=1280,
            spp=LOW[scene],
            runs=4,
            seed=42,
            program=PROGRAM,
            raw=True,
        )


def score(root, d):
    counters(d)
    assert 0 < load(d / "lease.json")["seconds"] < 600
    with (root / "round66/history.csv").open() as f:
        targets = {x["scene"]: x for x in csv.DictReader(f) if x["engine"] == "cycles"}
    eq = load(root.parent / "round1/eq6/results.json")
    board, _, text = canvas(2032, 1075)
    text(34, 52, "成片 128 档    /    对照实测 Cycles 显示图", 40, FG, True)
    text(
        1985,
        53,
        "eq6    ·    1280 × 720    ·    各自 8192 spp 参考",
        23,
        SOFT,
        False,
        "rm",
    )
    items = []
    for j, label in enumerate(
        ["Cycles 已计时图", "原路径", "新内核基线", "优化追踪", "优化后减采样"]
    ):
        text(37 + 395 * j, 123, label, 24, FG, True)
    for i, scene in enumerate(SAFE):
        cy = targets[scene]
        assert digest(Path(cy["png"])) == cy["sha256"]
        metrics = Ref(eq[scene]["ref"]["png"]).measure(cy["png"])
        assert all(float(cy[k]) == v for k, v in metrics.items())
        neo = Ref(eq[scene]["nbref"]["png"])
        y = 176 + i * 414
        text(36, y, TITLES[scene], 23, MINT, True)
        for j, name in enumerate(["cycles", *ARMS, "low"]):
            if name == "cycles":
                point = {
                    "scene": scene,
                    "mode": name,
                    "spp": cy["spp"],
                    "ms": cy["ms"],
                    "trace": "",
                    "denoise": "",
                    "drift": "",
                    "eligible": True,
                    **metrics,
                }
                src = cy["png"]
            else:
                dst = d / scene / name
                r = load(dst / "actual.json")
                assert (
                    r["seed"] == 42
                    and r["spp"] == (LOW if name == "low" else CAP)[scene]
                )
                assert (
                    r["denoiser"] == "oidn-quality-metal"
                    and r["device"] == "metal"
                    and not any(r["limits"])
                )
                assert len(r["ms"]) == 3 and median(r["ms"]) == r["warm_ms"]
                plan = load(dst / "plan.json")
                log = (dst / "gpu.log").read_text()
                assert ("preset=true fixed=true" in log) == (name in ("fast", "low"))
                assert ("sort_hits=true" in log) == (
                    name in ("fast", "low") and scene == SAFE[0]
                )
                assert "projected true" not in log
                assert (
                    plan["flags"]["NB_PHYSICS_REFERENCE"] == "0"
                    and plan["flags"]["NB_CORE_PACED"] == "1"
                )
                assert (
                    plan["flags"]["NB_ADAPTIVE"] == "0"
                    and plan["flags"]["NB_WAVEFRONT"] == "1"
                )
                assert plan["input"] == digest(pm.work / "scenes" / (scene + ".nb"))
                src = png(d, scene, name)
                q = neo.measure(src)
                ok = r["drift"] == 0 and gate(q, metrics)
                point = {
                    "scene": scene,
                    "mode": name,
                    "spp": r["spp"],
                    "ms": r["warm_ms"],
                    "trace": r["trace_ms"],
                    "denoise": r["denoise_ms"],
                    "drift": r["drift"],
                    "eligible": ok,
                    **q,
                }
            items.append(point)
            x = 37 + 395 * j
            tile(board, src, x, y + 27, 368)
            text(
                x,
                y + 265,
                f"{float(point['ms']):.0f} ms   ·   {point['spp']} spp",
                21,
                MINT if point["eligible"] else GOLD,
                True,
            )
            text(x, y + 305, f"{point['psnr']:.3f} dB   SSIM {point['ssim']:.6f}", 19)
            text(
                x,
                y + 343,
                f"细节 {point['edge_db']:.2f} dB   离群 {point['outliers']} px",
                19,
                SOFT,
            )
    text(
        36,
        1020,
        "青色通过，橙色未过。仅比较显示图质量。历史 Cycles 与本轮主动限流的 Neo 计时条件不同，此处不报物理等价倍数。",
        22,
        SOFT,
    )
    board.save(d / "compare.png")
    save(d / "speed.csv", items)
    print((d / "speed.csv").read_text())


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    d = root / "round69"
    if sys.argv[2] == "run":
        assert PROGRAM.is_file() and not (d / SAFE[0]).exists()
        mb.batch(d, str(root), "worker")
    elif sys.argv[2] == "worker":
        worker(d)
    elif sys.argv[2] == "score":
        score(root, d)
    else:
        raise SystemExit(2)
