"""Audit per-command limits and condition each contrast on the same holder."""

import re
import sys
from pathlib import Path
from statistics import median

from physics_r2_report import read
from trace_pair162 import folder, g, load, pm
from trace_score161 import save


def audit(root):
    d = root / "round162"
    p = load(d / "batch.json")
    arms = read(d / "cases.csv")
    detailed = []
    labels = set()
    for i, block in enumerate(p["blocks"]):
        pair = []
        toggles = []
        for r in block:
            k = r["scene"]
            name = "AB"[r["arm"]]
            if k not in g.PRODUCTS:
                continue
            item = next(
                a
                for a in arms
                if a["scene"] == k and a["arm"] == name and int(a["pair"]) == r["pair"]
            )
            loc = Path(item["file"]).parent
            assert loc.name == folder(d, r).name
            x = load(loc / "actual.json")
            mark = load(loc / "checked.json")
            assert mark["order"] == i
            owner = d / mark["lease"]
            if (owner / "shared.json").exists():
                owner = Path(load(owner / "shared.json")["owner"])
            if item["source"] == "rejected":
                lock = load(owner / "rejected.json")
                assert lock["eligible"] is False
            else:
                lock = load(owner / "lease.json")
            assert 0 < lock["seconds"] < 600
            assert int(item["owner"]) == lock["holder"]
            is_product = k in g.PRODUCTS
            receipt = load(loc / "receipt.json") if is_product else {}
            params = receipt["flags"] if is_product else r["flags"]
            assert all(
                params["NB_CORE_" + j] == str(r["arm"])
                for j in ("SOBOL4", "REFLECT_SUPPORT")
            )
            toggles.append(
                {
                    key: z
                    for key, z in params.items()
                    if key
                    not in (
                        "NB_CORE_SOBOL4",
                        "NB_CORE_REFLECT_SUPPORT",
                        "BENCH_DUMP_LINEAR",
                    )
                }
            )
            assert x["device"] == "metal"
            if is_product:
                assert receipt["sha"] == p["build"]["executable"]
                assert receipt["input"] == r["job"]["input"]
            record = (loc / "gpu.log").read_text()
            expect = 4 if is_product else 5
            guard = re.findall(
                r"ray limits traversal=(\d+) shadow=(\d+) bounce=(\d+)", record
            )
            cmds = re.findall(
                r"commands n=(\d+) p50=([\d.]+) p99=([\d.]+) max=([\d.]+)", record
            )
            device = re.findall(r"gpu kernel\s+([\d.]+) ms", record)
            assert len(guard) == len(cmds) == len(device) == expect
            assert not any(sum(map(int, r)) for r in guard)
            bands = (
                [None] * expect if is_product else load(loc / "bounds.json")["record"]
            )
            assert len(bands) == expect
            for j, (limits, cmd, gpu, band) in enumerate(
                zip(guard, cmds, device, bands, strict=True)
            ):
                v = j - 1 if is_product else j
                hot = 0 < j <= 3
                detailed.append(
                    {
                        "scene": k,
                        "pair": r["pair"],
                        "order": item["order"],
                        "arm": name,
                        "seed": int(item["seed"]),
                        "lease": lock["holder"],
                        "source": item["source"],
                        "frame": j,
                        "timed": hot,
                        "commands": int(cmd[0]),
                        "p50": cmd[1],
                        "p99": cmd[2],
                        "maximum": cmd[3],
                        "texture_commands": band[0] if band else "",
                        "texture_paths_max": band[1] if band else "",
                        "texture_ms_max": band[2] if band else "",
                        "gpu_ms": float(gpu),
                        "trace_ms": x["trace" if is_product else "trace_ms"][v]
                        if hot
                        else "",
                        "ms": x["ms"][v] if hot else "",
                        **dict(
                            zip(
                                ("traversal", "shadow", "bounce"),
                                map(int, limits),
                                strict=True,
                            )
                        ),
                        "log_sha": pm.digest(loc / "gpu.log"),
                    }
                )
                labels.add(k)
            pair.append(item)
        if block[0]["scene"] not in g.PRODUCTS:
            continue
        assert toggles[0] == toggles[1]
        assert pair[0]["owner"] == pair[1]["owner"]
    save(d / "safety.csv", detailed)
    totals = []
    for name in sorted(labels):
        frames = [z for z in detailed if z["scene"] == name]
        result = {
            "scene": name,
            "source": frames[0]["source"],
            "frames": len(frames),
            "timed": sum(v["timed"] for v in frames),
            "commands": sum(v["commands"] for v in frames),
            "longest_ms": max(float(v["maximum"]) for v in frames),
            "max_band": max(int(v["texture_paths_max"] or 0) for v in frames),
        }
        for key in ("traversal", "shadow", "bounce"):
            result[key] = sum(v[key] for v in frames)
        for arm in "AB":
            keep = [v for v in frames if v["arm"] == arm and v["timed"]]
            result[arm + "_gpu_ms"] = median(
                median(v["gpu_ms"] for v in keep if v["pair"] == i)
                for i in sorted({q["pair"] for q in keep})
            )
        totals.append(result)
    assert len(labels) == 2 and len(detailed) == 96
    save(d / "safety_summary.csv", totals)


if __name__ == "__main__":
    audit(Path(sys.argv[1]).resolve())
