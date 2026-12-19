"""Create the human-readable aggregate CSV and preserve raw measurements."""
import csv
import json
import statistics as stats
from collections import defaultdict
from pathlib import Path
import sys
from bench import SCRATCH, H, W, N, mp4
import hashlib
import shutil

OUT = Path(__file__).parent


def passes(x, target):
    return (x["psnr"] >= target["psnr"] - .3 and x["ssim"] >= target["ssim"] - .003
            and x["tmae"] <= 1.10 * target["tmae"])


def summarize():
    grouped = defaultdict(list)
    measured = SCRATCH / "runs.jsonl"
    raw = measured.read_text()
    for r in map(json.loads, raw.splitlines()):
        if r["key"] != "ref":
            grouped[r["scene"], r["key"]].append(r)
    rows = []
    timings = ["process_ms", "export_ms", "trace_gpu_ms", "post_gpu_ms", "replay_gpu_ms", "as_ms",
               "geometry_ms", "pipe_ms", "flush_ms"]
    for (scene, key), runs in grouped.items():
        q = SCRATCH / f"{scene}-{key}.json"
        if not q.exists():
            raise FileNotFoundError(q)
        scores = json.loads(q.read_text())
        trials = [x for x in runs if x["label"].startswith("trial")] or runs[-1:]
        assert hashlib.sha256(mp4(scene, key).read_bytes()).hexdigest() == trials[-1]["sha256"]
        row = dict(scene=scene, key=key, runs=len(trials))
        row.update({k: stats.median(x.get(k, 0.) for x in trials) for k in timings})
        row.update(scores)
        row["miss_pct"] = 100. * trials[-1].get("misses", 0) / (N * H * W)
        rows.append(row)
    for scene in sorted({r["scene"] for r in rows}):
        subset = [r for r in rows if r["scene"] == scene]
        for t in ("d4", "d12"):
            target = next(r for r in subset if r["key"] == t)
            baseline = min(r["process_ms"] for r in subset if r["key"][0] in "di" and passes(r, target))
            for r in subset:
                r["pass_"+t] = passes(r, target)
                r["speed_to_"+t] = baseline / r["process_ms"] if passes(r, target) else None
        for r in subset:
            print(f"{scene:<9} {r['key']:<14} {r['runs']} {r['process_ms']:7.1f} {r['export_ms']:7.1f} "
                  f"{r['psnr']:6.2f} {r['ssim']:.5f} {r['tmae']:5.3f} {r['min_psnr']:6.2f} "
                  f"{r['miss_pct']:6.3f}% {r['speed_to_d4'] or 0:6.2f}× {r['speed_to_d12'] or 0:6.2f}×")
    if "--save" in sys.argv:
        assert rows and all(r["unique"] == N for r in rows)
        with (OUT / "summary.csv").open("w") as f:
            writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        (OUT / "runs.jsonl").write_text(raw)
        (OUT / "sources").mkdir(exist_ok=True)
        for s, key in [("interior", "k3-10-1.3"), ("perfume", "k1-12-1.0")]:
            for k in ("d4", key):
                shutil.copyfile(mp4(s, k), OUT / "sources" / mp4(s, k).name)
        with (OUT / "frames.csv").open("w") as f:
            writer = csv.writer(f, lineterminator="\n")
            for i, r in enumerate(rows):
                with (SCRATCH / f"{r['scene']}-{r['key']}.csv").open() as seq:
                    records = csv.reader(seq)
                    titles = next(records)
                    if not i:
                        writer.writerow(["scene", "key", *titles])
                    for line in records:
                        writer.writerow([r["scene"], r["key"], *line])


if __name__ == "__main__":
    summarize()
