"""Untimed AOV recovery in a fresh FIFO turn. Never replace the original timed log or image."""

import json
import os
import re
from pathlib import Path

import metal_batch as mb
import product_metal as pm
from paired_pacing import save
from product_linear import load
from trace_breakdown import HITS


def supplement(root, n=132):
    mb.locked()
    original = root / "round128"
    replay = root / f"round{n}" / "diagnostics"
    replay.mkdir()
    exe = pm.work / "v141/gpu_bench"
    rows = []
    batch = load(original / "batch.json")
    assert (
        batch["snapshot"] == "5a346b4ad019"
        and load(original / "lease.json")["seconds"] < 270
    )
    assert (
        pm.work / "source-v141/crates/neoblender-render/src/metal_pt.metal"
    ).read_bytes() == (
        pm.work / "source-v129/crates/neoblender-render/src/metal_pt.metal"
    ).read_bytes()
    for j in batch["jobs"]:
        mb.locked()
        mode = j["mode"]
        src = original / j["scene"] / mode
        plan = load(src / "plan.json")
        rec = load(src / "actual.json")
        assert rec["device"] == "metal" and not rec["drift"] and not any(rec["limits"])
        dest = replay / mode
        dest.mkdir()
        args = plan["cmd"]
        assert (
            args[1] == "still"
            and args[6] == "4"
            and plan["input"] == pm.digest(Path(args[2]))
            and plan["sha256"] == batch["sha"]
        )
        flags = plan["flags"]
        assert (
            flags["NB_CORE_PACED"]
            == flags["BENCH_REQUIRE_GPU"]
            == flags["NB_PHYSICS_REFERENCE"]
            == "1"
        )
        assert flags["NB_CORE_TRACE_PATHS"] == "16384"
        cmd = [str(exe), *args[1:6], "1", str(dest)]
        log = mb.run_child(
            cmd,
            {**os.environ, **flags, "BENCH_DUMP_LINEAR": str(dest / "linear.f32")},
            dest / "gpu.log",
        )
        (report,) = [json.loads(x) for x in log.splitlines() if x.startswith("{")]
        assert (
            report["device"] == "metal"
            and report["seed"] == j["seed"]
            and report["ms"] == []
        )
        assert "Metal retry" not in log and re.findall(HITS, log) == [("0", "0", "0")]
        bounds = re.findall(
            r"(?:glass refill tiles|trace tiles)=\d+ [^\n]*?max_paths=(\d+) max_ms=([\d.]+)",
            log,
        )
        assert len(bounds) == 2 and all(
            0 < int(size) <= 16384 and 0 < float(t) <= 12 for size, t in bounds
        )
        for key in ("raw", "normal", "albedo", "oidn", "f32"):
            assert (dest / f"linear.{key}").stat().st_size == 1280 * 720 * 12
        rows.append(
            {
                "mode": mode,
                "program": pm.digest(exe),
                "timed": pm.digest(src / "linear.f32"),
                "check": pm.digest(dest / "linear.f32"),
                "input": plan["input"],
            }
        )
    save(replay / "identity.csv", rows)
    print(
        "AOV diagnostic matches",
        sum(r["timed"] == r["check"] for r in rows),
        flush=True,
    )


def attach(root):
    import shutil

    from physics_r2_report import read

    (d,) = [
        root / f"round{n}/diagnostics"
        for n in [132, 140]
        if (root / f"round{n}/diagnostics/identity.csv").exists()
    ]
    rows = read(d / "identity.csv")
    assert len(rows) == 9
    for r in rows:
        src = d / r["mode"]
        dst = root / "round128/perfume_glass" / r["mode"]
        if r["check"] != r["timed"]:
            print("unmatched", r["mode"])
            continue
        assert (
            pm.digest(dst / "linear.f32") == pm.digest(src / "linear.f32") == r["timed"]
        )
        for key in ("raw", "normal", "albedo", "oidn"):
            filename = f"linear.{key}"
            if not (dst / filename).exists():
                shutil.copyfile(src / filename, dst / filename)
            assert pm.digest(src / filename) == pm.digest(dst / filename)
    shutil.copyfile(d / "identity.csv", root / "round128/diagnostic.csv")


if __name__ == "__main__":
    import sys

    attach(Path(sys.argv[1]).resolve())
