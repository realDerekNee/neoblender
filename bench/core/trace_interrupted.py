"""Round 73. Score images from a discarded batch offline, never rank a partial sweep."""

import csv
import sys
from pathlib import Path

import product_metal as pm
from paired_pacing import save
from physics_r2_report import FG, GOLD, MINT, SOFT, canvas
from product_linear import load
from product_score import Ref, gate
from trace_breakdown import SAFE
from trace_equal import NAMES, modes, schedule
from trace_panels import TITLES, counters, png, tile


def interrupted(root):
    d = root / "round73"
    assert not (d / "lease.json").exists()
    reject = load(d / "discard.json")
    assert reject["exit"] == 76 and reject["speedup"] is None
    assert reject["failed_limits"] is None and 0 < reject["seconds"] < 600
    failed = d / reject["failed_case"]
    assert not (failed / "actual.json").exists()
    log = (failed / "gpu.log").read_text()
    for phrase in (
        "commands n=192 ",
        "trace command 193 failed (2)",
        "before CPU fallback",
        "preset=false fixed=false sort_hits=false",
        "kIOGPUCommandBufferCallbackErrorHang",
    ):
        assert phrase in log
    assert "ray limits" not in log and "Metal retry" not in log
    assert not list(failed.glob("*.png"))
    seeds, caps = schedule(d)
    with (root / "round66/history.csv").open() as f:
        targets = {r["scene"]: r for r in csv.DictReader(f) if r["engine"] == "cycles"}
    eq = load(root.parent / "round1/eq6/results.json")
    receipts = counters(d)
    assert sum(r["n"] for r in receipts) == 32
    groups = []
    for i, seed in enumerate(seeds):
        for scene in SAFE[:: (-1 if i % 2 else 1)]:
            order = modes(scene, d)
            for arm in order[i:] + order[:i]:
                p = d / scene / f"{arm}_{seed}"
                state = "not_run"
                if p == failed:
                    state = "failed_warmup"
                elif p.exists():
                    assert seed == 42 and (p / "actual.json").exists()
                    state = "discarded"
                groups.append(
                    {
                        "scene": scene,
                        "mode": arm,
                        "seed": seed,
                        "spp": caps[scene],
                        "status": state,
                        "qualified": False,
                        "ms": "",
                        "speedup": "",
                    }
                )
    assert len(groups) == reject["planned_groups"]
    assert [r["status"] for r in groups] == ["discarded"] * 8 + ["failed_warmup"] + [
        "not_run"
    ] * 23
    save(d / "speed.csv", groups)

    board, _, text = canvas(2036, 1080)
    text(38, 53, "已出图的种子 42    /    本批计时全部作废", 38, FG, True)
    text(
        1996,
        52,
        "手机 120 spp     ·     香水 192 spp     ·     720p",
        22,
        SOFT,
        False,
        "rm",
    )
    scores = []
    for j, sc in enumerate(SAFE):
        y = 126 + 447 * j
        text(39, y, TITLES[sc], 26, MINT, True)
        cy = targets[sc]
        assert pm.digest(Path(cy["png"])) == cy["sha256"]
        target = Ref(eq[sc]["ref"]["png"]).measure(cy["png"])
        assert all(float(cy[k]) == v for k, v in target.items())
        ref = Ref(eq[sc]["nbref"]["png"])
        for k, arm in enumerate(["cycles", *modes(sc, d)]):
            x = 39 + 395 * k
            if arm == "cycles":
                title = f"Cycles 历史图    {cy['spp']} spp 上限"
                src = Path(cy["png"])
                q = target
            else:
                title = NAMES[arm]
                p = d / sc / f"{arm}_42"
                src = png(d, sc, p.name)
                actual = load(p / "actual.json")
                assert actual["seed"] == 42 and actual["spp"] == caps[sc]
                assert actual["linear_hash"] == pm.digest(p / "linear.f32")
                q = ref.measure(src)
                scores.append(
                    {
                        "scene": sc,
                        "mode": arm,
                        "seed": 42,
                        "spp": caps[sc],
                        **q,
                        "gate4": gate(q, target),
                        "drift": actual["drift"],
                        "png_sha256": pm.digest(src),
                        "qualified": False,
                    }
                )
            text(x, y + 51, title, 22, FG, True)
            tile(board, src, x, y + 81, 368)
            text(x, y + 324, f"PSNR {q['psnr']:.3f}    SSIM {q['ssim']:.6f}", 20, FG)
            text(
                x,
                y + 364,
                f"细节 {q['edge_db']:.3f} dB    离群 {q['outliers']} px",
                20,
                SOFT,
            )
    text(
        38,
        1036,
        "第二个种子在香水基线预热时中断。这里只复核已完成的图像，没有四种子结果，也没有有效的速度排名。",
        22,
        GOLD,
    )
    board.save(d / "compare.png")
    save(d / "seed.csv", scores)
    print((d / "seed.csv").read_text())


if __name__ == "__main__":
    interrupted(Path(sys.argv[1]).resolve())
