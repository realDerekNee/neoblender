"""Count only fully completed locked trials. Dispatch statistics do not imply reliability of longer jobs."""

import re
import sys
from collections import Counter

from product_score import root, subjects
from score import csvout, records


def tally(stage, scene):
    d = root / f"round{stage}"
    items = Counter()
    for p in sorted(d.glob(scene + "_*.jsonl")):
        runs = records(p)
        log = p.with_suffix(".log").read_text()
        items["discarded"] += log.count("DISCARD")
        items["retry_markers"] += log.count("nb: Metal retry ")
        assert "clear / flock" in log
        last = log.split("clear / flock")[-1]
        assert "DISCARD" not in last and "Metal retry" not in last
        blocks = re.split(r"hb: metal (?=pso |wf )", last)[1:]
        assert len(blocks) == len(runs) * (3 if stage == 17 else 4), p
        for i, log in enumerate(blocks):
            if not log.startswith("wf "):
                items["fused"] += 1
                continue
            items["calls"] += 1
            r = runs[i // (len(blocks) // len(runs))]
            assert r["device"] == "metal" and (r["w"], r["h"]) == (1280, 720)
            cap = r["spp"]
            film = r["w"] * r["h"]
            live = re.findall(r"nb: active (\d+)/921600 after (\d+)", log)
            samples = film * cap
            if live:
                ((count, first),) = live
                samples = film * int(first) + int(count) * (cap - int(first))
            else:
                assert "adapt 0.000" in log
            items["camera_paths"] += samples
            items["largest_call"] = max(items["largest_call"], samples)
            (jobs,) = re.findall(r"gpu kernel\s+[.0-9]+ ms \((\d+) command buffers", log)
            items["commands"] += int(jobs)
    return {
        "round": stage,
        "scene": scene,
        "wavefront_calls": items["calls"],
        "fused_excluded": items["fused"],
        "wavefront_camera_paths": items["camera_paths"],
        "largest_wavefront_call": items["largest_call"],
        "wavefront_buffers": items["commands"],
        "discarded_groups": items["discarded"],
        "all_retry_markers": items["retry_markers"],
    }


end = int(sys.argv[2]) if len(sys.argv) > 2 else 20
rows = [tally(stage, s) for stage in range(16, end + 1) for s in subjects]
for stage in range(16, end + 1):
    calls = sum(r["wavefront_calls"] + r["fused_excluded"] for r in rows if r["round"] == stage)
    assert calls == {16: 72, 17: 78, 18: 120, 19: 36, 20: 36, 21: 36}[stage], stage
csvout(root / f"round{end}" / "exposure.csv", rows)
for k in rows[0]:
    if k not in ("scene", "round"):
        print(k, (max if k.startswith("largest") else sum)(r[k] for r in rows))

if end == 21:
    leases = []
    for log in sorted((root / "round21").glob("*.log")):
        text = log.read_text()
        clean = text.split("clear / flock")[-1]
        assert "DISCARD" not in clean and "Metal retry" not in clean
        (at,) = re.findall(r"clear / flock \+ PID \d+ (\S+)", text)
        blocks = clean.count("hb: metal wf ")
        assert blocks == 4
        leases.append(
            {
                "case": log.stem,
                "acquired_local": at,
                "wavefront_calls": blocks,
                "collisions": text.count("DISCARD"),
                "retry_markers": text.count("Metal retry"),
            }
        )
    assert len(leases) == 9
    csvout(root / "round21" / "leases.csv", sorted(leases, key=lambda r: r["acquired_local"]))
