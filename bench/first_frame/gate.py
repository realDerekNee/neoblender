"""Score previews and final frames against the SAME independent Cycles images.

Run on saved outputs only. Timing qualifies only for fresh requests whose
actual output crosses every metric on both independent references.
"""
import argparse
import json
import sys
from pathlib import Path
from statistics import median

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "production"))
from score import passes_gate, quality, read


def score_pair(candidate, anchors, gates):
    if len(anchors) != 2 or len(gates) != 2:
        raise ValueError("need two independent anchors")
    values = [quality(candidate, ref) for ref in anchors]
    return dict(scores=[q.tolist() for q in values],
                qualifies=all(passes_gate(q, g) for q, g in zip(values, gates)))


def evaluate(cycles, neo, tags, repeats=()):
    baseline = read(cycles / "cycles.json")
    if (baseline["spp"] != 4 or not baseline["denoise"] or not baseline["device"]
            or not baseline["file_to_png_ms"] or baseline["ref"]):
        raise ValueError("invalid Cycles tier")

    def matches(row):
        return all(row[k] == baseline[k] for k in ("name", "height", "width", "exposure"))

    anchors = []
    seeds = set(baseline["seeds"])
    for name in ("refA", "refB"):
        r = read(cycles / (name + ".json"))
        if (not matches(r) or not r["ref"] or r["denoise"] or r["spp"] != 512
                or len(r["seeds"]) != 1 or seeds.intersection(r["seeds"])
                or r["frame"] != baseline["frame"] or r["device"] != baseline["device"]):
            raise ValueError("invalid or duplicate reference")
        seeds.update(r["seeds"])
        anchors.append(Image.open(cycles / (name + ".png")).convert("RGB"))
    if np.array_equal(*map(np.asarray, anchors)):
        raise ValueError("identical reference files")
    timings, thresholds = [], []
    sources = set()
    for folder in (cycles, *repeats):
        row = read(folder / "cycles.json")
        if (folder.resolve() in sources or not matches(row) or not 0 < row["file_to_png_ms"] < float("inf")
                or any(row[k] != baseline[k] for k in
                       ("frame", "device", "seeds", "spp", "blender", "denoise", "ref"))):
            raise ValueError("duplicate or incompatible Cycles baseline")
        sources.add(folder.resolve())
        timings.append(row["file_to_png_ms"])
        image = Image.open(folder / "cycles.png").convert("RGB")
        thresholds.append([quality(image, ref) for ref in anchors])
    # One noisy baseline must not lower any of the six requirements.
    gates = np.max(thresholds, axis=0)
    measured = {}
    for tag in tags:
        row = read(neo / (tag + ".json"))
        if (not matches(row) or not row["agx_exact"] or row["seeds"] != baseline["seeds"]
                or row["device"] != "metal" or row.get("edits") or row.get("ref")):
            raise ValueError("different scene, seed or device")
        cold = bool(row.get("pipeline") and row.get("variant")
                    and not any(row.get(k) for k in ("cache_hit", "archive", "pipeline_pack", "resident", "blender_pool")))
        for final in range(1 + bool(row.get("refinement"))):
            name = tag + ("-full" if final else "")
            stats = row["refinement"] if final else row
            if stats["device"] != "metal" or stats["denoiser"] != row["denoiser"]:
                raise ValueError("different refinement path")
            elapsed = stats["file_to_full_ms" if final else "file_to_png_ms"]
            q = score_pair(Image.open(neo / (name + ".png")), anchors, gates)
            measured[name] = dict(q, resolution=384 if final else row.get("mip_size", 384),
                                  cold=cold, spp=row["spp"], elapsed_ms=elapsed,
                                  meets_target=bool(cold and q["qualifies"] and 0 < elapsed < 500))
    return dict(columns=["RGB PSNR", "SSIM", "detail PSNR"], cycles_ms=median(timings), cycles_runs_ms=timings,
                gates=[g.tolist() for g in gates], measured=measured)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cycles", type=Path)
    p.add_argument("neo", type=Path)
    p.add_argument("tags", nargs="+")
    p.add_argument("--repeat-baseline", action="append", type=Path, default=[],
                   help="additional matching Cycles folder for the strictest per-metric thresholds")
    args = p.parse_args()
    print(json.dumps(evaluate(args.cycles, args.neo, args.tags, args.repeat_baseline), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
