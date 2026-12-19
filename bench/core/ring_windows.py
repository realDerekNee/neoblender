"""Only the two reported failing intervals, split into bounded isolated jobs. No timings."""

import contextlib
import json
import os
import re
from pathlib import Path

from run import job, root
from score import csvout

os.environ.update(
    NB_BENCH_STOP_ON_RESET="1",
    NB_CORE_DIFFUSE="0",
    NB_CACHE_DIR=str(Path("target/single/cache").resolve()),
    MTL_DEBUG_LAYER="1",
    MTL_SHADER_VALIDATION="1",
    MTL_SHADER_VALIDATION_REPORT_TO_STDERR="1",
)
stage = "round22"
work = Path("target/single/ring")
out = root / stage
out.mkdir(exist_ok=True)
rows = []
for y, height, start, stop, size in [(120, 40, 1638, 1701, 7), (0, 360, 7668, 7677, 3)]:
    for base in range(start, stop, size):
        tag = f"ring_{y}_{base}"
        info = out / (tag + ".jsonl")
        logfile = out / (tag + ".log")
        if not info.exists():
            print(tag, flush=True)
            with logfile.open("a") as log, contextlib.redirect_stderr(log):
                job(
                    stage,
                    tag,
                    "NB_RENDER_CORE=1",
                    "NB_WAVEFRONT=1",
                    "NB_CORE_DIAGNOSTICS=1",
                    "NB_ADAPTIVE=0",
                    "NB_DEBUG=1",
                    f"NB_REPLAY_OFFSET={base}",
                    work / "core_bench",
                    work / "ring.nb",
                    "metal",
                    size,
                    f"0,{y},640,{height}",
                    f"@/{tag}.png",
                    640,
                    360,
                )
        data = json.loads(info.read_text())
        assert data == {"device": "metal", "spp": size, "rect": [0, y, 640, height]}
        logs = logfile.read_text().split("clear / flock")[-1]
        assert not re.search("Error|[Vv]alidation failure|DISCARD|Metal retry", logs)
        seen = base
        for begin, n, raw in re.findall(r"ring-check (\d+) (\d+) (\[.+?\])", logs):
            assert int(begin) == seen
            seen += int(n)
            counters = json.loads(raw)
            fields = (
                "segments",
                "bad_segments",
                "bad_hits",
                "bad_samples",
                "bad_queue",
                "shadows",
                "bad_shadows",
                "max_guard_in",
                "hits",
                "contact_hits",
                "bad_throughput",
            )
            assert len(counters) == len(fields)
            assert all(not v for key, v in zip(fields, counters) if key.startswith("bad_"))
            rows.append(
                dict(start=begin, stop=seen, y=y, paths=640 * height * int(n), **dict(zip(fields, counters)))
            )
        assert seen == base + size
assert sum(r["paths"] for r in rows) == 640 * (360 * 9 + 40 * 63)
csvout(out / "ring.csv", rows)
