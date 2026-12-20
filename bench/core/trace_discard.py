"""Read only complete image outputs of R89. Never reconstruct a successful timing receipt."""

import sys
from pathlib import Path

import trace_adaptive as ta
from paired_pacing import save
from physics_r2_report import FG, GOLD, SOFT, canvas
from product_linear import image, load, tile
from trace_breakdown import SAFE
from trace_frontier import stages
from trace_panels import TITLES, counters
from trace_tune import plan


def review(root):
    d = root / "round89"
    assert not (d / "lease.json").exists()
    batch = load(d / "batch.json")
    assert batch == plan(89)
    tail = d / "perfume_glass/old128_365"
    log = (tail / "gpu.log").read_text()
    assert "kIOGPUCommandBufferCallbackErrorInnocentVictim" in log
    assert (
        "Metal trace command 722 failed" in log and not (tail / "actual.json").exists()
    )
    assert log.count("ray limits traversal=0 shadow=0 bounce=0") == 2
    sys.path.insert(0, str(Path(".audit/tools-r6/bench/physics").resolve()))
    import accept as a

    spec = ta.config(root)
    ta.tc.verify(root / "round70/cycles", spec)
    counters(d)
    rows = []
    for job in batch["jobs"]:
        p = d / job["scene"] / job["mode"]
        if p == tail:
            continue
        data = stages(p, job, batch, spec)
        assert data["same_schedule"] and data["drift"] == 0
        v = image(p / "linear.f32", 1280, 720).astype(float)
        r = image(
            root / "round70/cycles" / f"{job['scene']}_{job['seed']}.f32", 1280, 720
        ).astype(float)
        rows.append(
            {
                "scene": job["scene"],
                "mode": job["mode"].rsplit("_", 1)[0],
                "seed": job["seed"],
                "avg_spp": data["avg_spp"],
                "tile_count": data["tiles"],
                "max_command_ms": data["max_ms"],
                "energy_pct": a.meanerr(v, r),
                "linear_pct": a.nrmse(v, r),
                "timing_eligible": False,
                "hash": data["hash"],
            }
        )
    assert len(rows) == 50
    save(d / "diagnostics.csv", rows)
    board, _, txt = canvas(1592, 992)
    txt(37, 53, "第 89 轮    /    图像诊断", 37, FG, True)
    txt(1550, 53, "设备恢复    ·    全批耗时作废", 26, GOLD, True, "rm")
    for j, (sc, m) in enumerate(zip(SAFE, ["j10s96", "t5s80"], strict=True)):
        y = 119 + j * 427
        for col, (label, mode) in enumerate(
            [("Cycles", None), ("R6 原路径", "old128"), ("R6 新内核", m)]
        ):
            x = 36 + 514 * col
            txt(
                x,
                y,
                TITLES[sc] + "    ·    " + label + ("   /   " + mode if mode else ""),
                23,
                FG,
                True,
            )
            p = (
                d / sc / (mode + "_233") / "linear.f32"
                if mode
                else root / f"round70/cycles/{sc}_233.f32"
            )
            board.paste(tile(image(p, 1280, 720), 488, 275), (x, y + 34))
            if mode:
                values = [r for r in rows if r["mode"] == mode and r["scene"] == sc]
                worst = max(r["linear_pct"] for r in values)
                txt(
                    x,
                    y + 350,
                    f"已完成 {len(values)}/3    ·    最差线性 {worst:.3f}%",
                    23,
                    SOFT if worst <= 6 else GOLD,
                )
            else:
                txt(x, y + 350, "种子 233    ·    上限 128 spp", 23, SOFT)
    txt(
        36,
        959,
        "下排原路径的种子 365 未完成。只读写入了完整回执的画面，不取故障期间的预热图。",
        21,
        SOFT,
    )
    board.save(d / "compare.png")
    for sc in SAFE:
        for mode in dict.fromkeys(v["mode"] for v in rows if v["scene"] == sc):
            group = [v for v in rows if v["scene"] == sc and v["mode"] == mode]
            print(
                sc,
                mode,
                len(group),
                round(max(v["linear_pct"] for v in group), 4),
                round(max(abs(v["energy_pct"]) for v in group), 4),
            )
    print("peak", max(v["max_command_ms"] for v in rows))


if __name__ == "__main__":
    review(Path(sys.argv[1]).resolve())
