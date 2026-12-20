"""Archive only the failed R76 receipt. Never turn partial work into a speed claim."""

import re
import sys
from pathlib import Path

import trace_match as tm
from paired_pacing import save
from physics_r2_report import FG, GOLD, SOFT, canvas
from product_linear import image, load, tile
from trace_breakdown import HITS, SAFE, dump


def main(root):
    d = root / "round76"
    plan = load(d / "batch.json")
    assert not (d / "lease.json").exists()
    fifo = (d / "queue.log").read_text().splitlines()
    assert len(fifo) == 2
    assert all("pid 91412 " in row and "nb-render-core " in row for row in fifo)
    assert " take " in fifo[0] and " free " in fifo[1]
    sys.path.insert(0, str(tm.timed.AUDIT))
    import accept as a

    logs, table, hit = [], [], []
    name = SAFE[0]
    cycle = image(root / f"round70/cycles/{name}_233.f32", 1280, 720).astype(float)
    panel, _, txt = canvas(1730, 565)
    txt(30, 45, "手机    /    仅保留预热图", 34, FG, True)
    txt(1700, 45, "第 76 轮    ·    整批计时无效", 27, GOLD, True, "rm")
    txt(
        30,
        98,
        "单种子 233    ·    1280 × 720    ·    128 spp 上限    ·    独立种子未执行",
        22,
        SOFT,
    )
    frames = [("Cycles  存档", cycle)]
    titles = {"ref_233": "新内核", "mat_233": "材质特化", "net_233": "分区快档"}
    for job in plan["jobs"]:
        sc, arm, n = job["scene"], job["mode"], job["runs"]
        folder = d / sc / arm
        done, failed = 0, 0
        row = {
            "scene": sc,
            "arm": arm,
            "planned": n,
            "ms": None,
            "speedup": None,
            "qualified": None,
            "warmup_nrmse_pct": None,
            "warmup_bias_pct": None,
        }
        if folder.exists():
            assert sc == name and arm in titles
            logs.append(arm)
            assert load(folder / "plan.json")["sha256"] == plan["sha"]
            log = (folder / "gpu.log").read_text()
            hits = re.findall(HITS, log)
            for i, (t, s, b) in enumerate(hits):
                assert int(t) == int(s) == int(b) == 0
                hit.append(
                    {
                        "scene": sc,
                        "arm": arm,
                        "index": i,
                        "completed": True,
                        "traversal": t,
                        "shadow": s,
                        "bounce": b,
                    }
                )
            done = len(hits)
            if not (folder / "actual.json").exists():
                assert arm == "net_233" and done == 2
                assert "Metal failure trace command 27," in log
                assert "[wf spp 26..27 lanes 921600]" in log
                assert "00000005:kIOGPUCommandBufferCallbackErrorInnocentVictim" in log
                assert "DISCARD" in (d / "failed-command.log").read_text()
                hit.append(
                    {
                        "scene": sc,
                        "arm": arm,
                        "index": done,
                        "completed": False,
                        "traversal": None,
                        "shadow": None,
                        "bounce": None,
                    }
                )
                failed = 1
            else:
                assert done == n
            rgb = image(folder / "linear.f32", 1280, 720).astype(float)
            frames.append((titles[arm], rgb))
            row.update(
                warmup_nrmse_pct=a.nrmse(rgb, cycle),
                warmup_bias_pct=a.meanerr(rgb, cycle),
            )
        row.update(
            completed=done,
            failed=failed,
            not_attempted=n - done - failed,
            status="discarded" if done else "not_run",
        )
        table.append(row)
    assert logs == list(titles)
    totals = {
        k: sum(r[k] for r in table)
        for k in ("planned", "completed", "failed", "not_attempted")
    }
    assert list(totals.values()) == [120, 10, 1, 109]
    dump(
        d / "discard.json",
        dict(
            **totals,
            valid_timing=False,
            queue_pid=91412,
            command=27,
            sample_range=[26, 27],
            stage="trace",
            code="InnocentVictim",
            cause=None,
        ),
    )
    save(d / "speed.csv", table)
    save(d / "counters.csv", hit)
    for j, (label, rgb) in enumerate(frames):
        x = 30 + 420 * j
        txt(x, 159, label, 25, FG, True)
        panel.paste(tile(rgb, 400, 225), (x, 192))
        if j:
            txt(x, 450, f"线性误差   {a.nrmse(rgb, cycle):.2f}%", 21, SOFT)
        else:
            txt(x, 450, "第 70 轮实测图", 21, SOFT)
    txt(
        30,
        520,
        "后续热帧的主追踪命令在设备恢复时被丢弃。此图只供排查，不计入同画质比较。",
        23,
        GOLD,
    )
    panel.save(d / "compare.png")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
