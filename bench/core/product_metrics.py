"""Audit every measured group, sample counts at each stop and seam strips against the unclipped reference."""

import json
import re
import sys
from statistics import median

import numpy as np
from product_score import root, rows_of, studio, subjects
from score import csvout, pixels, records


def clean(path):
    full = path.read_text()
    log = full.split("clear / flock")[-1]
    assert log != full and all(
        x not in log
        for x in (
            "DISCARD",
            "Metal retry",
            "GPU rendering failed",
            "region denoise failed",
            "preserving original",
        )
    )
    return log


def audit(d):
    leases = []
    for f in sorted(d.glob("*.jsonl")):
        log = clean(f.with_suffix(".log"))
        data = records(f)
        assert all(r["device"] == "metal" for r in data)
        original = f.with_suffix(".log").read_text()
        leases.append(
            {
                "group": f.stem,
                "acquired_local": log.splitlines()[0].split()[-1],
                "discarded": original.count("DISCARD"),
                "retries": original.count("nb: Metal retry "),
                "calls": log.count("hb: metal wf "),
            }
        )
    for f in sorted(d.glob("*_cyclecontrol.log")):
        log = clean(f)
        original = f.read_text()
        meta = json.loads(
            (
                d / "cycles_check" / (f.stem.removesuffix("_cyclecontrol") + ".json")
            ).read_text()
        )
        assert meta["device"] == "METAL" and meta["gpus"] and meta["warm_ms"] > 0
        leases.append(
            {
                "group": f.stem,
                "acquired_local": log.splitlines()[0].split()[-1],
                "discarded": original.count("DISCARD"),
                "retries": original.count("nb: Metal retry "),
                # Blender's receipt aggregates four runs and has no dispatch log.
                "calls": "",
            }
        )
    csvout(d / "leases.csv", leases)


def profile(d, *, raw_only=False):
    out = []
    rect = d.name == "round39"
    vector = d.name == "round50"
    variants = ("local", "rect") if rect else ("packed", "fixed")
    if vector:
        variants = ("scalar", "vector")
        prev = json.loads((d.parent / "round49/recipe.json").read_text())
        new = json.loads((d / "recipe.json").read_text())
        assert prev["binary"] == "v51" and new == {**prev, "binary": "v52"}
    if rect:
        prev = json.loads((d.parent / "round38/recipe.json").read_text())
        new = json.loads((d / "recipe.json").read_text())
        assert new == {**prev, "binary": "v39", "rect": 1}
    for scene in subjects:
        for name in variants:
            tag = d / f"{scene}_pass_{name}"
            log = clean(tag.with_suffix(".log"))
            times = re.findall(
                r"resolve=([.0-9]+)ms traversal=([.0-9]+)ms .* shading=([.0-9]+)ms shadow traversal=([.0-9]+)ms",
                log,
            )
            assert len(times) == 4
            q, t, s, h = [round(median(map(float, v)), 4) for v in zip(*times[1:])]
            img = pixels(records(tag.with_suffix(".jsonl"))[0]["png"])
            if rect:
                counts = re.findall(r"nb: fixed local entries (\d+)", log)
                if name == "rect":
                    assert len(counts) == 4 and len(set(counts)) == 1
                else:
                    assert not counts
            if name == variants[0]:
                other = img
            delta = abs(img - other) * 255
            if not raw_only:
                if rect or vector:
                    other_dir = "round49" if vector else "round38"
                    folder = d if name == variants[1] else d.parent / other_dir
                    full = np.stack(
                        [
                            pixels(
                                records(folder / f"{scene}_shared{seed}.jsonl")[0]["png"]
                            )
                            for seed in new["seeds"]
                        ]
                    )
                else:
                    full = pixels(records(d / f"{scene}_{name}.jsonl")[0]["png"])
                if name == variants[0]:
                    baseline = full
            out.append(
                {
                    "scene": scene,
                    "variant": name,
                    **({"entries": counts[0] if counts else ""} if rect else {}),
                    "camera_queues_ms": q,
                    "intersect_ms": t,
                    "shade_ms": s,
                    "shadow_ms": h,
                    "raw_changed_px": int((delta.max(-1) > 0).sum()),
                    "raw_max": round(delta.max()),
                    "final_changed_px": "" if raw_only else int((abs(full - baseline).max(-1) > 0).sum()),
                    "final_max": "" if raw_only else round(abs(full - baseline).max() * 255),
                }
            )
    csvout(d / "shading.csv", out)


def allocation(d):
    out = []
    seams = []
    references = json.loads((studio / "eq5" / "results.json").read_text())
    for r in rows_of(d / "measurements.csv"):
        scene, name, cap = r["scene"], r["setting"], int(r["spp"])
        key = d / f"{scene}_{name}"
        log = clean(key.with_suffix(".log"))
        blocks = re.split(r"hb: metal wf +", log)[1:]
        data = records(key.with_suffix(".jsonl"))
        idx = next(i for i, v in enumerate(data) if v["spp"] == cap)
        assert len(blocks) == len(data) * 4
        selected = blocks[4 * idx : 4 * (idx + 1)]
        counts = []
        widths = []
        for b in selected:
            checks = [
                (int(t), int(n))
                for n, t in re.findall(r"nb: active (\d+)/921600 after (\d+)", b)
            ]
            prev, total, live = 0, 0, 921600
            for stop, after in checks + [(cap, 0)]:
                assert stop > prev and 0 <= after <= live
                total += (stop - prev) * live
                prev, live = stop, after
            counts.append(total)
            network = re.findall(
                r"left: (\d+), right: (\d+), step: (\d+) .*?network (\d+)x720", b
            )
            if "oidn region" in b:
                assert len(network) == 1
            widths.append(tuple(map(int, network[0])) if network else (0, 0, 1, 1280))
        assert checks and len(checks) <= 4
        assert len(set(widths)) == 1 and len(set(counts)) == 1, (widths, counts)
        l, rgt, step, net = widths[0]
        assert 1280 - l - rgt + (l + rgt) // step == net
        out.append(
            {
                "scene": scene,
                "setting": name,
                "cap": cap,
                "dim": checks[0][0] if len(checks) == 4 else "",
                "dim_live_pct": round(checks[0][1] / 9216, 3)
                if len(checks) == 4
                else "",
                "surround": checks[-3][0] if len(checks) >= 3 else "",
                "surround_live_pct": round(checks[-3][1] / 9216, 3)
                if len(checks) >= 3
                else "",
                "pilot": checks[-2 if len(checks) >= 3 else 0][0],
                "after_pilot_pct": round(
                    checks[-2 if len(checks) >= 3 else 0][1] / 9216, 3
                ),
                "middle": checks[-1][0] if len(checks) > 1 else "",
                "to_cap_pct": round(checks[-1][1] / 9216, 3),
                "avg_spp": round(counts[0] / 921600, 3),
                "paths": counts[0],
                "full_lo": l,
                "full_hi": 1280 - rgt,
                "margin_stride": step,
                "network_width": net,
                "trace_ms": r["trace_ms"],
                "denoise_ms": r["denoise_ms"],
                "ms": r["ms"],
                "passed": r["passed"],
            }
        )
        if step > 1:
            ref = pixels(references[scene]["nbref"]["png"])
            x = pixels(data[idx]["png"])
            for seam in [l, 1280 - rgt]:
                if seam <= 0 or seam >= 1280:
                    continue
                delta = x[:, seam - 8 : seam + 8] - ref[:, seam - 8 : seam + 8]
                slope = (
                    abs(
                        (x[:, seam] - x[:, seam - 1])
                        - (ref[:, seam] - ref[:, seam - 1])
                    )
                    * 255
                )
                seams.append(
                    {
                        "scene": scene,
                        "setting": name,
                        "cap": cap,
                        "seam": seam,
                        "rms16": round(float(np.sqrt(np.mean(delta**2))) * 255, 4),
                        "gradient_p99": round(float(np.quantile(slope, 0.99)), 3),
                        "gradient_peak": round(float(slope.max()), 3),
                    }
                )
    csvout(d / "allocation.csv", out)
    csvout(d / "seams.csv", seams)


if __name__ == "__main__":
    for stage in sys.argv[2:]:
        d = root / stage
        audit(d)
        if stage in ("round22", "round39", "round50"):
            profile(d)
        allocation(d)
