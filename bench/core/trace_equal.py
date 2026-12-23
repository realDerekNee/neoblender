"""Check the two pre-selected display points at identical fixed work on all paths."""

import csv
import sys
from pathlib import Path
from statistics import median

import metal_batch as mb
import product_metal as pm
from paired_pacing import save
from physics_r2_report import FG, GOLD, MINT, SOFT, canvas
from product_linear import load
from product_score import Ref, gate
from trace_breakdown import SAFE, execute
from trace_display import LOW
from trace_match import PROGRAM, TUNED
from trace_panels import TITLES, counters, png, tile

SEEDS = (42, 233, 9941)
ARMS = {
    "native": {**pm.flags["reference"], "NB_WAVEFRONT": "0"},
    "old": pm.flags["reference"],
    "base": {},
    "fast": TUNED,
    "packed": {
        **TUNED,
        "NB_CORE_AUX": "packed",
        "NB_CORE_ROI": "16",
        "NB_CORE_OIDN_BATCH": "1",
    },
}
NAMES = {
    "native": "原路径融合",
    "old": "原路径波前",
    "base": "新内核基线",
    "fast": "优化追踪",
    "packed": "优化追踪与分区降噪",
}


def schedule(d):
    if d.name == "round73":
        return (*SEEDS, 365), {SAFE[0]: 120, SAFE[1]: 192}
    assert d.name == "round71"
    return SEEDS, LOW


def modes(scene, d):
    if d.name == "round73":
        # Only native classic for each product, plus the three core steps.
        return ["native" if scene == SAFE[0] else "old", "base", "fast", "packed"]
    return list(ARMS) if scene == SAFE[0] else list(ARMS)[1:]


def worker(d):
    mb.locked()
    seeds, caps = schedule(d)
    for i, seed in enumerate(seeds):
        for scene in SAFE[:: (-1 if i % 2 else 1)]:
            order = modes(scene, d)
            for name in order[i:] + order[:i]:
                execute(
                    d,
                    scene,
                    f"{name}_{seed}",
                    {"NB_PHYSICS_REFERENCE": "0", "DENOISE": "1", **ARMS[name]},
                    w=1280,
                    spp=caps[scene],
                    runs=4,
                    seed=seed,
                    program=PROGRAM,
                    raw=True,
                )


def score(root, d):
    seeds, caps = schedule(d)
    counters(d)
    assert 0 < load(d / "lease.json")["seconds"] < 600
    with (root / "round66/history.csv").open() as f:
        targets = {x["scene"]: x for x in csv.DictReader(f) if x["engine"] == "cycles"}
    eq = load(root.parent / "round1/eq6/results.json")
    panel, _, text = canvas(2036, 1092)
    text(38, 52, "同一份采样预算    /    追踪与降噪分开核算", 39, FG, True)
    text(
        1992,
        53,
        f"720p   ·   {len(seeds)} 个种子   ·   每次调用都检查触顶",
        22,
        SOFT,
        False,
        "rm",
    )
    rows = []
    summary = []
    for j, scene in enumerate(SAFE):
        cy = targets[scene]
        assert pm.digest(Path(cy["png"])) == cy["sha256"]
        target = Ref(eq[scene]["ref"]["png"]).measure(cy["png"])
        assert all(float(cy[k]) == v for k, v in target.items())
        ref = Ref(eq[scene]["nbref"]["png"])
        y = 135 + 448 * j
        text(39, y, TITLES[scene] + f"    /    {caps[scene]} spp", 25, MINT, True)
        for name in modes(scene, d):
            points = []
            for seed in seeds:
                dest = d / scene / f"{name}_{seed}"
                r = load(dest / "actual.json")
                cfg = load(dest / "plan.json")["flags"]
                assert all(cfg[k] == v for k, v in ARMS[name].items())
                assert cfg["NB_ADAPTIVE"] == cfg["NB_PHYSICS_REFERENCE"] == "0"
                assert (
                    r["seed"] == seed
                    and r["spp"] == caps[scene]
                    and not any(r["limits"])
                )
                assert (
                    r["denoiser"] == "oidn-quality-metal"
                    and len(r["ms"]) == 3
                    and median(r["ms"]) == r["warm_ms"]
                )
                log = (dest / "gpu.log").read_text()
                assert ("hb: metal wf" in log) == (name != "native")
                assert ("preset=true fixed=true" in log) == (name in ("fast", "packed"))
                assert ("sort_hits=true" in log) == (
                    scene == SAFE[0] and name in ("fast", "packed")
                )
                assert "projected true" not in log
                q = ref.measure(png(d, scene, dest.name))
                item = {
                    "scene": scene,
                    "mode": name,
                    "spp": r["spp"],
                    "seed": seed,
                    "ms": r["warm_ms"],
                    "trace_ms": r["trace_ms"],
                    "den_ms": r["denoise_ms"],
                    "bands": log.count("oidn region Band"),
                    "drift": r["drift"],
                    "gate4": gate(q, target),
                    "valid": not r["drift"] and gate(q, target),
                    **q,
                }
                points.append(item)
                rows.append(item)
            row = {
                "scene": scene,
                "mode": name,
                "spp": caps[scene],
                "cy_ms": cy["ms"],
                "cy_spp": cy["spp"],
                "accepted": sum(x["valid"] for x in points),
                "display_pass": sum(x["gate4"] for x in points),
                "max_drift": max(x["drift"] for x in points),
                "bands": sum(x["bands"] for x in points),
                **{
                    k: median(x[k] for x in points)
                    for k in ("ms", "trace_ms", "den_ms")
                },
                **{
                    k: min(x[k] - target[k] for x in points)
                    for k in ("psnr", "ssim", "edge_db")
                },
                "outliers_margin": min(
                    target["outliers"] - x["outliers"] for x in points
                ),
            }
            summary.append(row)
        choice = ["cycles", "native" if j == 0 else "old", "base", "fast", "packed"]
        for i, name in enumerate(choice):
            x = 39 + 395 * i
            if name == "cycles":
                src = cy["png"]
                title = "Cycles 已计时图"
                number = f"{float(cy['ms']):.1f} ms"
                extra = f"{cy['spp']} spp 上限   ·   eq6"
                ok = True
            else:
                src = png(d, scene, name + "_42")
                title = NAMES[name]
                r = next(
                    v for v in summary if v["scene"] == scene and v["mode"] == name
                )
                number = f"{r['ms']:.1f} ms    通过 {r['accepted']}/{len(seeds)}"
                extra = f"追踪 {r['trace_ms']:.0f}    降噪 {r['den_ms']:.0f} ms"
                ok = r["accepted"] == len(seeds)
            text(x, y + 52, title, 22, FG, True)
            tile(panel, src, x, y + 82, 368)
            text(x, y + 327, number, 22, MINT if ok else GOLD, True)
            text(x, y + 370, extra, 20, SOFT)
    text(
        38,
        1041,
        "图示种子 42。每个种子都要追平 Cycles 的四项显示指标且无重复漂移。历史 Cycles 只用于显示门槛，物理结果另列。",
        22,
        SOFT,
    )
    panel.save(d / "compare.png")
    save(d / "speed.csv", summary)
    save(d / "seed.csv", rows)
    print((d / "speed.csv").read_text())


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    tag = sys.argv[3] if len(sys.argv) > 3 else "round71"
    assert tag in ("round71", "round73")
    d = root / tag
    if sys.argv[2] == "run":
        assert not d.exists() and PROGRAM.is_file()
        assert all(
            load(root / "round69" / s / "low/actual.json")["spp"] == LOW[s]
            for s in SAFE
        )
        mb.batch(d, str(root), "worker", tag)
    elif sys.argv[2] == "worker":
        worker(d)
    elif sys.argv[2] == "score":
        score(root, d)
    else:
        raise SystemExit(2)
